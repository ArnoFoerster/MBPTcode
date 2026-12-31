"""The quasiparticle Hamiltonian H_QP(k) of one-shot G0W0 and the self-energy between bands behind it.

  * the rules that take Sigma_c to the Fermi level, on poles whose sum is known;
  * asking for the matrix changes no level, and the levels are its diagonal, on both time grids;
  * Sigma_c between bands in aluminium by three routes: interpolation points, poles, and the first step of k-point scGW, which has the
    Fermi function in its static screening where the other two count nearly empty levels as empty;
  * a mesh of three k-points against the threefold supercell, where momenta that are wrong by a sign show;
  * Sigma_x - v_xc between bands: its diagonal is that of today, Hartree-Fock has none, and that of a slab kernel is what the
    diagonal of mixed orbitals gives;
  * H follows any mixing of equal levels and a phase of every orbital, and at -k it is the complex conjugate in the atomic orbitals:
    between bands closely, the energies to a part of their spread, since the continuation magnifies rounding;
  * the middle of a gap is that of the energies in the matrix, not of satellites;
  * the q -> 0 head stands on the diagonal alone, as in the form S G S of scGW;
  * a metal: the levels are those of `quasiparticle_levels`, and a constant in the exchange drops out;
  * a gap at T = 0: the levels are those of `qp_energy_thc`, both routes agree, and what the place of mu in the gap changes;
  * one evaluation makes one build of the self-energy, in `qp_energy_thc` too;
  * a second solution of the equation of a level is named, with and without a gap, and moves nothing;
  * what is refused, and what is flagged.
"""
import copy
import dataclasses
import functools
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf.pbc import gto, scf

from src.Base.numerics.constants import HARTREE_TO_EV, IR_EPS
from src.Base.utils.grids.grids import gauss_legendre_grid, minimax_time_grid
from src.Base.utils.grids.matsubara import matsubara_frequencies
from src.SingleReference.Periodic import pbc_isdf_gw as gw
from src.SingleReference.Periodic import pbc_occupations
from src.SingleReference.Periodic import pbc_qp_hamiltonian as qph
from src.SingleReference.Periodic import pbc_self_energy as pse
from src.SingleReference.Periodic.pbc_integrals import get_momentum_transfer_map
from src.SingleReference.Periodic.pbc_isdf import build_isdf_kpts
from src.SingleReference.Periodic.pbc_isdf_rpa import chemical_potential_from_mf
from src.SingleReference.Periodic.pbc_quasiparticle_mu import ROUTES, quasiparticle_levels
from src.SingleReference.Periodic.pbc_scgw import ir_pair
from src.SingleReference.Periodic.pbc_scgw_sigma import KPointDFScreening, gw_self_energy_k, reference_greens_function_k

from tests.test_pbc_head_one_shot import interpolated, solved
from tests.test_pbc_quasiparticle_mu import OUTER, above_one, aluminium, swapped, two_as_strong, without_a_quasiparticle
from tests.test_pbc_slab_head import solved as layer

pytestmark = pytest.mark.filterwarnings('ignore::RuntimeWarning')
MEV = 1e3 * HARTREE_TO_EV
ROW = 'three in a row'                       # diamond on 3x1x1: q and -q differ
ALPHA = 12


def between(n):
    return ~np.eye(n, dtype=bool)


def adjoint(m):
    return m.conj().swapaxes(-1, -2)


def with_phases(mf):
    """(mf with a phase on every orbital, the phases as diagonal matrices). In a crystal with inversion the elements between bands can
    be made real, where a swapped index or a missing conjugate does not show."""
    e, other = np.asarray(mf.mo_energy), copy.copy(mf)
    phases = np.exp(2j * np.pi * np.random.default_rng(11).random(e.shape))
    other.mo_coeff = np.asarray(mf.mo_coeff) * phases[:, None]
    return other, np.array([np.diag(p) for p in phases])


# --- the rules for the step to mu -------------------------------------------

def poles(gap):
    """Residues of rank one between three bands, and poles at least `gap` from mu = 0 on either side."""
    rng = np.random.default_rng(3)
    v = rng.normal(size=(12, 3)) + 1j * rng.normal(size=(12, 3))
    return np.einsum('si,sj->sij', v, v.conj()), gap * (1.0 + 4.0 * rng.random(12)) * np.where(np.arange(12) % 2, 1.0, -1.0)


def test_the_rule_from_imaginary_frequencies():
    residues, at = poles(1.0)
    w = matsubara_frequencies(np.arange(4), 200.0, 'fermion')
    rules = gw.fermi_level_rules(w)
    assert np.allclose(rules[0], [225.0 / 192.0, -25.0 / 128.0, 9.0 / 384.0, 0.0], atol=1e-14)
    values = np.einsum('sij,sw->wij', residues, 1.0 / (1j * w - at[:, None]))
    got = np.einsum('rw,wij->rij', rules[:3], 0.5 * (values + adjoint(values)))
    want, scale = np.einsum('sij,s->ij', residues, -1.0 / at), np.abs(residues).max()
    assert np.abs(got[0] - want).max() < 1e-7 * scale
    assert np.abs(got[0] - want).max() < np.abs(got[1] - want).max()
    slope = np.tensordot(rules[3], (values - adjoint(values)) / 2j, axes=1)
    assert np.abs(slope - np.einsum('sij,s->ij', residues, -1.0 / at ** 2)).max() < 1e-6 * scale


def test_the_rule_on_the_time_grid_of_a_gap():
    residues, at = poles(0.4)
    tau = 0.5 * minimax_time_grid(18, 0.4, 2.0)[0]
    decay = np.exp(-np.abs(at)[:, None] * tau)
    branches = [np.einsum('sij,st->tij', sign * residues[part], decay[part]) for sign, part in ((-1.0, at < 0), (1.0, at > 0))]
    got = np.einsum('brt,btij->rij', gw.gap_rules(tau, 0.4, 2.0), np.array(branches))
    want, scale = np.einsum('sij,s->ij', residues, -1.0 / at), np.abs(residues).max()
    assert np.abs(got[0] - want).max() < 1e-5 * scale
    assert np.abs(got[1:3] - want).max() < 1e-3 * scale                  # the polynomials end at the fourth and the sixth order
    assert np.abs(got[3] - np.einsum('sij,s->ij', residues, -1.0 / at ** 2)).max() < 1e-3 * scale


# --- Sigma_c between bands ---------------------------------------------------

def on_both_grids(name, levels, pairs, head=None):
    """{grid: what the build returns} for a crystal of `test_pbc_head_one_shot`."""
    _, d, _ = solved(name)
    X, V, term, Pi = interpolated(name)
    e, f, n = d.mo_energy, d.mo_occ, d.nocc[0]
    mu = 0.5 * (e[:, n - 1].max() + e[:, n].min())
    kmesh, (rW, rS) = (3, 1, 1), gw.self_energy_fit_ranges_k(e, f, mu)
    inner, tau = gauss_legendre_grid(64, w0=0.5 * rW[0])[0], 0.5 * minimax_time_grid(18, *rS)[0]
    top = gw.self_energy_range_k(e, f, rW[1], mu)
    term = term if head else None
    return {'minimax': gw.sigma_c_minimax_levels(X, V, Pi(inner, bool(head)), e, f, kmesh, levels, inner, np.array([-0.4, 0.4, 2.0]),
                                                 tau, mu=mu, ranges=(rW, rS), head=term, pairs=pairs),
            'matsubara': gw.sigma_c_matsubara_levels(X, V, Pi(gw.bosonic_sampling(300.0, top), bool(head)), e, f, kmesh, 300.0, top,
                                                     levels, mu=mu, head=term, pairs=pairs)}


@pytest.mark.parametrize('head', [False, True])
def test_the_matrix_changes_no_level_and_has_them_on_its_diagonal(head):
    levels = [(1, 3), (0, 4), (1, 0)]
    alone, both = on_both_grids(ROW, levels, None, head), on_both_grids(ROW, levels, [(k, n, n) for k, n in levels], head)
    assert np.array_equal(alone['minimax'], both['minimax'][0])
    assert np.array_equal(alone['matsubara'][0], both['matsubara'][0])
    for got in (both['minimax'], (both['matsubara'][0], both['matsubara'][2])):
        assert np.abs(got[1].pairs - got[0]).max() < 1e-12
        assert np.abs(got[1].at_mu - adjoint(got[1].at_mu)).max() < 1e-10
    a, b = both['minimax'][1].at_mu, both['matsubara'][2].at_mu
    print(f'one grid against the other: at mu {np.abs(a[0] - b[0]).max() * MEV:.4f} meV, slope {np.abs(a[3] - b[3]).max():.1e}')
    assert np.abs(a[0] - b[0]).max() * MEV < 0.1 and np.abs(a[3] - b[3]).max() < 1e-3


def of_scgw(mf, beta, reach, mu, head=False):
    """Sigma_c between bands at mu + i w of the four lowest Matsubara frequencies, (nk, 4, n, n), of the first step of k-point scGW."""
    grid = ir_pair(beta, reach, IR_EPS)
    G = reference_greens_function_k(grid, np.asarray(mf.mo_energy), mf.mo_coeff, mu)
    sigma = gw_self_energy_k(grid, KPointDFScreening(mf, head=head), G, head=head)
    to_iw = 0.5 * beta * grid.basis['fermion'].uhat(np.arange(4)).T @ grid._fit_tau
    return np.array([c.conj().T @ np.tensordot(to_iw, s, axes=1) @ c for c, s in zip(mf.mo_coeff, sigma)])


def test_three_routes_agree_between_the_bands_of_aluminium(monkeypatch):
    """The one-shot routes screen with the filling of `screening_occupation` at zero frequency. scGW makes its screening from G, whose
    filling is the Fermi function. So the poles agree with scGW where that filling is switched off, and what it changes is all that is
    left between them otherwise."""
    mf, _ = with_phases(aluminium())
    beta, mu, n = 50.0, chemical_potential_from_mf(mf), np.shape(mf.mo_energy)[1]
    pairs = [(k, p, r) for k in range(5) for p in range(n) for r in range(n)]
    got = {route: ROUTES[route](mf, [(0, 0)], beta, mu, None, points, pairs=pairs)
           for route, points in (('thc', dict(alpha=20)), ('gdf', {}))}
    with monkeypatch.context() as patch:              # a filling below this is nothing, and at 0 the slope divides by zero
        patch.setattr(pbc_occupations, 'PBC_STATIC_FILLING_CUT', 1e-30)
        got['fermi function'] = ROUTES['gdf'](mf, [(0, 0)], beta, mu, None, {}, pairs=pairs)
    lowest = {route: band.pairs.reshape(5, n, n, -1)[..., [int(np.argmin(np.abs(w - np.pi / beta)))]]
              for route, (_, w, band) in got.items()}
    first = of_scgw(mf, beta, 6.0, mu)
    scgw = first[:, 0]
    off = {'points': lowest['thc'][..., 0] - lowest['gdf'][..., 0], 'scGW': scgw - lowest['fermi function'][..., 0],
           'filling': lowest['gdf'][..., 0] - lowest['fermi function'][..., 0]}
    print({name: f'{np.abs(o[:, between(n)]).max() * MEV:.3f} meV, with the diagonal {np.abs(o).max() * MEV:.3f}' for name, o in off.items()},
          f'of {np.abs(scgw[:, between(n)]).max() * MEV:.0f}')
    assert np.abs(scgw[:, between(n)]).max() * MEV > 100.0
    assert np.abs(off['points']).max() * MEV < 5.0 and np.abs(off['scGW']).max() * MEV < 0.05
    assert np.abs(off['filling']).max() * MEV > 1.0                       # 20 times that bar: seen if the filling is lost
    rows = [got[route][2].at_mu for route in ('thc', 'gdf')]
    assert np.abs((rows[0] - rows[1])[:3, :, between(n)]).max() * MEV < 1.0
    assert np.abs((rows[0] - rows[1])[3]).max() < 2e-2


# --- folding -----------------------------------------------------------------

HEIGHT = 3.6
UNIT = [('H', 0.0, 0.0, 0.0), ('H', 0.0, 0.0, 1.2), ('He', 1.5, 0.0, 0.9)]


def chain(ncell, kmesh):
    """A chain of H2 and He without inversion symmetry. The default fit of the integrals misses 4 meV of the elements between bands."""
    fit = {atom: [[l, [0.15 * 2.0 ** i, 1.0]] for l in range(4) for i in range(9)] for atom in ('H', 'He')}
    cell = gto.M(atom=[(s, (x, y, z + i * HEIGHT)) for i in range(ncell) for s, x, y, z in UNIT], basis='gth-szv',
                 pseudo='gth-pade', a=np.diag([4.0, 4.0, HEIGHT * ncell]), verbose=0)
    mf = scf.KRHF(cell, cell.make_kpts(kmesh), exxdiv=None).density_fit(auxbasis=fit)
    mf.conv_tol = 1e-11
    mf.kernel()
    assert mf.converged
    return mf


def test_a_mesh_folds_onto_its_supercell():
    """And the points agree with the poles in this chain, where no choice of the phases makes the elements real."""
    mf = chain(1, [1, 1, 3])
    small, large = (qph.quasiparticle_hamiltonian(m, route='gdf') for m in (mf, chain(3, [1, 1, 1])))
    points = qph.quasiparticle_hamiltonian(mf, npoints=20 * len(small.matrix[0]))
    off = np.abs((points.matrix - small.matrix)[:, between(len(small.matrix[0]))]).max() * MEV
    print(f'chain, points against poles between bands: {off:.3f} meV of {np.abs(small.matrix[:, between(3)]).max() * MEV:.0f}')
    assert off < 0.5
    folded = np.sort(np.linalg.eigvalsh(small.matrix).ravel())
    whole = np.linalg.eigvalsh(large.matrix[0])
    diagonal = np.sort(small.energies.ravel())
    print(f'folding: {np.abs(folded - whole).max() * MEV:.4f} meV; without the elements between bands '
          f'{np.abs(diagonal - whole).max() * MEV:.2f}')
    assert np.abs(folded - whole).max() * MEV < 0.05
    assert np.abs(diagonal - whole).max() * MEV > 1.0


# --- the exchange ------------------------------------------------------------

def test_the_exchange_between_bands_has_that_of_today_on_its_diagonal(monkeypatch):
    """From the same operators, which are made once here: with several threads pyscf adds up its integrals in another order in every run."""
    mf = aluminium()
    monkeypatch.setattr(pse, '_exchange_operators', functools.lru_cache(maxsize=None)(pse._exchange_operators))
    for exxdiv in (None, 'ewald'):
        got, today = pse.exchange_minus_vxc_matrix(mf, exxdiv), pse.get_exchange_minus_vxc(mf, exxdiv)
        assert np.array_equal(np.einsum('knn->kn', got.value).real, today.value) and np.all(got.shift == 0.0)
        assert np.abs(got.value - adjoint(got.value)).max() < 1e-8
        if exxdiv is None:
            bare = got.value
    n, (other, turn) = bare.shape[1], with_phases(mf)
    assert np.abs(pse.exchange_minus_vxc_matrix(other).value - adjoint(turn) @ bare @ turn).max() < 1e-9
    assert np.abs(bare[:, between(n)]).max() > 1e-3
    assert np.abs((got.value - bare)[:, between(n)]).max() < 1e-10


def test_hartree_fock_has_no_exchange_correction():
    mf, _, _ = solved(ROW)
    got = pse.exchange_minus_vxc_matrix(mf, 'ewald')
    assert np.abs(got.value).max() < 1e-7 and got.shift is got.value and got.exxdiv == 'ewald'


def test_the_exchange_of_a_slab_kernel_between_bands():
    """<p|K|r> from the diagonal of (p + r)/sqrt 2 and (p + i r)/sqrt 2, for pairs of empty bands, which leave the density."""
    mf, kernel, d = layer('normal')
    mf, _ = with_phases(mf)
    got, today = pse.exchange_minus_vxc_matrix(mf, coulG_fn=kernel), pse.get_exchange_minus_vxc(mf, coulG_fn=kernel)
    assert got.exxdiv == 'slab'
    assert np.abs(np.einsum('knn->kn', got.value).real - today.value).max() < 1e-9
    assert np.abs(got.value - adjoint(got.value)).max() < 1e-9
    k, first = 1, d.nocc[0]
    size = np.abs(got.value[k, first:, first:] * between(d.nmo - first))
    p, r = np.array(np.unravel_index(size.argmax(), size.shape)) + first
    parts = []
    for factor in (1.0, 1j):
        mixed = copy.copy(mf)
        mixed.mo_coeff = np.array(mf.mo_coeff, dtype=complex)
        mixed.mo_coeff[k][:, p] = (mf.mo_coeff[k][:, p] + factor * mf.mo_coeff[k][:, r]) / np.sqrt(2.0)
        value = pse.get_exchange_minus_vxc(mixed, coulG_fn=kernel, kn=k, states=[p]).value[k, p]
        parts.append(value - 0.5 * (today.value[k, p] + today.value[k, r]))
    print(f'element {p}, {r}: {got.value[k, p, r]:.6f} Ha, from mixed bands {parts[0]:.6f} - {parts[1]:.6f} i')
    assert abs(got.value[k, p, r]) > 1e-4 and abs(got.value[k, p, r] - (parts[0] - 1j * parts[1])) < 1e-8


# --- H of a crystal with a gap ----------------------------------------------

@functools.lru_cache(maxsize=None)
def crystal(head=True, route='thc'):
    mf, d, _ = solved(ROW)
    points = dict(npoints=ALPHA * d.nmo, ntau=18) if route == 'thc' else {}
    return qph.quasiparticle_hamiltonian(mf, route=route, exxdiv='ewald', head=head, **points)


def near(h, reach=15.0):
    """The eigenvalues of H (Ha, not from mu) within `reach` eV of the middle of the gap, others nan."""
    e = np.linalg.eigvalsh(h.matrix)
    return np.where(np.abs(e) * HARTREE_TO_EV < reach, e + h.mu, np.nan)


def test_the_levels_of_a_gap_are_those_of_the_driver():
    mf, d, _ = solved(ROW)
    h, states = crystal(), [d.nocc[0] - 1, d.nocc[0]]
    # at the first k-point the frontier levels are equal by symmetry, and their energies those of other combinations of them
    want = gw.qp_energy_thc(d.cell, mf, ALPHA * d.nmo, states=states, kn=1, ntau=18, exxdiv='ewald', head=True)
    print(f'against qp_energy_thc: {(h.energies[1, states] + h.mu - want) * MEV} meV')
    assert np.abs(h.energies[1, states] + h.mu - want).max() * MEV < 0.2
    assert np.abs(h.matrix - adjoint(h.matrix)).max() == 0.0
    assert h.mu_mean_field == pytest.approx(0.5 * (d.mo_energy[:, states[0]].max() + d.mo_energy[:, states[1]].min()))
    n = d.nocc[0]
    assert h.energies[:, :n].max() == pytest.approx(-h.energies[:, n:].min())
    assert h.spread.max() * MEV < 0.01


def test_both_routes_give_the_same_hamiltonian_of_a_gap():
    a, b = crystal(), crystal(route='gdf')
    off = between(a.matrix.shape[1])
    elements, levels = np.abs((a.matrix - b.matrix)[:, off]).max() * MEV, np.nanmax(np.abs(near(a) - near(b))) * MEV
    print(f'points against poles: elements between bands {elements:.2f} meV of {np.abs(b.matrix[:, off]).max() * MEV:.0f}, '
          f'eigenvalues within 15 eV of the gap {levels:.2f} meV')
    assert elements < 2.0 and levels < 3.0


def test_where_mu_is_in_the_gap():
    """Elements between bands move by the slope of Sigma_c times the distance, and eigenvalues near the gap in second order."""
    mf, d, _ = solved(ROW)
    h, n = crystal(), d.nocc[0]
    low, high = d.mo_energy[:, :n].max(), d.mo_energy[:, n:].min()
    root = h.energies + h.mu - h.mu_mean_field
    mean, off = 0.5 * (root[:, :, None] + root[:, None, :]), between(d.nmo)
    alone = np.array([[abs(d.mo_energy[k, p] - np.delete(d.mo_energy[k], p)).min() > 1e-5 for p in range(d.nmo)] for k in range(3)])
    both = alone[:, :, None] & alone[:, None, :] & off & (np.abs(mean) > 0.05)
    slope = h.at_own_energy[both] / mean[both]
    for part in (0.25, 0.75):
        mu = low + part * (high - low)
        moved = qph.quasiparticle_hamiltonian(mf, exxdiv='ewald', head=True, mu=mu, npoints=ALPHA * d.nmo, ntau=18)
        elements = (moved.matrix - h.matrix)[both]
        first = slope * (mu - h.mu_mean_field)
        levels = np.nanmax(np.abs(near(moved) - near(h))) * MEV
        print(f'mu at {part} of the gap of {(high - low) * HARTREE_TO_EV:.1f} eV: elements by up to {np.abs(elements).max() * MEV:.1f} '
              f'meV, beyond the slope {np.abs(elements - first).max() * MEV:.1f}, eigenvalues within 15 eV {levels:.2f}')
        assert np.abs(elements).max() * MEV > 5.0
        assert np.abs(elements - first).max() < 0.35 * np.abs(elements).max()
        assert levels < 5.0


def flags(h):
    return [entry['flag'] for entry in h.numerical_flags]


def with_and_without_a_quasiparticle(monkeypatch, n, outer, made=without_a_quasiparticle, start=()):
    """H of the crystal, and H with the self-energy `made` in the place of that of level n at the first k-point. Both from one self-energy and one
    exchange matrix: the continuation magnifies what two builds of either differ by in their last digits, by eight orders of magnitude.
    start: (None,) for a mean field without the exchange term of q = 0, which then shifts every
    occupied level. The head at q = 0 is refused for it and left out."""
    mf, d, _ = solved(ROW, *start)
    x, route, build = qph.exchange_minus_vxc_matrix(mf, 'ewald'), qph.GAP_ROUTES['thc'], []

    def once(*args, **kw):
        build.extend([] if build else [route(*args, **kw)])
        return build[0]

    def run(sigma):
        monkeypatch.setitem(qph.GAP_ROUTES, 'thc', sigma)
        return qph.quasiparticle_hamiltonian(mf, exchange_minus_vxc=x, head=not start, npoints=ALPHA * d.nmo, ntau=18)

    return run(once), run(swapped(once, 1, 0, n, outer, (x.value - x.shift)[0, n, n].real, made)), x.shift[0, n, n].real


def test_a_satellite_does_not_move_the_scale_of_h(monkeypatch):
    """The deepest level with its heaviest root above the lowest empty level: mu, and with it every other element, stays."""
    e = np.asarray(solved(ROW)[0].mo_energy)
    want, got, _ = with_and_without_a_quasiparticle(monkeypatch, 0, e[:, 4].min() + 0.1 - e[0, 0])
    moved = np.abs(got.energies - want.energies)
    moved[0, 0] = 0.0
    assert abs(got.mu - want.mu) < 1e-9 and moved.max() < 1e-9
    assert 'pbc_qp_hamiltonian' in flags(got) and 'pbc_qp_mu_uncertain' not in flags(got)


def test_an_edge_without_a_quasiparticle_gives_mu_and_a_flag(monkeypatch):
    """mu is the middle between the energies on the diagonal of H, also where one is no quasiparticle's."""
    e = np.asarray(solved(ROW)[0].mo_energy)
    want, got, _ = with_and_without_a_quasiparticle(monkeypatch, 3, OUTER)
    assert np.argmax(want.energies[:, :4]) == 3
    assert abs(got.energies[:, :4].max() + got.energies[:, 4:].min()) < 1e-12
    assert abs(got.energies[0, 3] + got.mu - e[0, 3] - without_a_quasiparticle(e[0, 3], e[0, 3], OUTER)) < 1e-6
    assert abs(got.energies[0, 4] + got.mu - want.energies[0, 4] - want.mu) < 1e-9 and abs(got.mu - want.mu) > 0.02
    assert 'pbc_qp_mu_uncertain' in flags(got) and 'pbc_qp_mu_uncertain' not in flags(want)


def test_a_second_solution_of_a_level_is_named(monkeypatch):
    """That of a level of a crystal with a gap, where nothing else moves, and of a level of aluminium 4 eV above the Fermi level."""
    e = np.asarray(solved(ROW, None)[0].mo_energy)
    want, got, shift = with_and_without_a_quasiparticle(monkeypatch, 0, OUTER, two_as_strong, start=(None,))
    assert (0, 0) not in want.second_roots and (0, 0) in got.second_roots
    assert abs(got.weights[0, 0] - 0.47) < 1e-3 and flags(got).count('pbc_qp_second_root') == 1
    # the exchange at q = 0 moves the level and both of its solutions
    (second, weight), = got.second_roots[0, 0]
    assert abs(weight - 0.42) < 1e-3 and abs(shift) > 0.1
    assert abs(second + got.mu - (e[0, 0] + shift + OUTER - 0.3)) < 1e-3
    said = next(entry['message'] for entry in got.numerical_flags if entry['flag'] == 'pbc_qp_second_root')
    assert f'level 0 at k-point 0: {(second + 0.3) * HARTREE_TO_EV:.1f}' in said and f'{second * HARTREE_TO_EV:.2f} eV (Z 0.42)' in said
    moved = np.abs(got.energies - want.energies)
    moved[0, 0] = 0.0
    assert moved.max() < 1e-9
    monkeypatch.setattr(qph, 'second_roots', lambda *args: [])
    without = with_and_without_a_quasiparticle(monkeypatch, 0, OUTER, two_as_strong, start=(None,))[1]
    assert without.second_roots == {} and np.allclose(without.matrix, got.matrix, rtol=0, atol=1e-6)
    h = metal()
    assert 'pbc_qp_second_root' in flags(h) and (0, 1) in h.second_roots and (0, 0) not in h.second_roots


def test_the_head_is_on_the_diagonal_alone():
    """As scGW has it, h(tau) S G S."""
    n = np.shape(solved(ROW)[0].mo_energy)[1]
    mf, d, _ = solved(ROW)
    mu = 0.5 * (d.mo_energy[:, d.nocc[0] - 1].max() + d.mo_energy[:, d.nocc[0]].min())
    rules = gw.fermi_level_rules(matsubara_frequencies(np.arange(4), 300.0, 'fermion'))[0]
    values = of_scgw(mf, 300.0, 12.0, mu, True) - of_scgw(mf, 300.0, 12.0, mu)
    want = np.einsum('w,kwij->kij', rules, 0.5 * (values + adjoint(values)))
    on, off = on_both_grids(ROW, [(0, 0)], [], True), on_both_grids(ROW, [(0, 0)], [], False)
    for grid, at in (('minimax', 1), ('matsubara', 2)):
        head = on[grid][at].at_mu[0] - off[grid][at].at_mu[0]
        print(f'{grid}: head {np.abs(want).max():.3e} Ha, difference {np.abs(head - want).max():.1e}, between bands '
              f'{np.abs(want[:, between(n)]).max():.1e}')
        assert np.abs(head - want).max() < 5e-5 and np.abs(want).max() > 0.02
        assert np.abs(want[:, between(n)]).max() < 1e-9 and np.abs(head[:, between(n)]).max() < 1e-12


def test_a_slab_with_its_head():
    mf, kernel, d = layer('normal')
    run = functools.partial(qph.quasiparticle_hamiltonian, mf, coulG_fn=kernel, npoints=ALPHA * d.nmo, ntau=18)
    h, bare, states = run(head=True), run(), [d.nocc[0] - 1, d.nocc[0]]
    want = gw.qp_energy_thc(d.cell, mf, ALPHA * d.nmo, states=states, kn=1, ntau=18, coulG_fn=kernel, head=True)
    assert np.abs(h.energies[1, states] + h.mu - want).max() * MEV < 0.01
    assert np.abs(h.energies[1, states] + h.mu - bare.energies[1, states] - bare.mu).min() * MEV > 10.0
    assert 'pbc_gw_no_head' in [entry['flag'] for entry in bare.numerical_flags]
    assert 'pbc_gw_no_head' not in [entry['flag'] for entry in h.numerical_flags]
    assert np.abs((h.matrix - bare.matrix)[:, between(d.nmo)]).max() * MEV < 0.05


# --- which orbitals ----------------------------------------------------------

def left_over(change, mo_energy, *hs):
    """(what a symmetry leaves of `change` between levels, on the levels over their `continuation`), meV and a ratio. change: in the
    orbitals of the levels, without the shift of mu. Rounding of 1e-12 in Sigma_c(i w), which differs between thread counts, moves a
    continued energy by a part of its spread; the elements between bands need no continuation."""
    spread = np.max([h.continuation for h in hs], axis=0) * MEV
    allowed = np.array([np.diag(row) for row in spread])
    for k, at in qph.equal_levels(mo_energy):           # one set shares its energies among its orbitals
        allowed[np.ix_([k], at, at)] = spread[k, at].max()
    on = allowed > 0.0
    return np.abs(change[~on]).max() * MEV, (np.abs(change[on]) * MEV / (allowed[on] + 0.01)).max()


def test_h_does_not_depend_on_the_choice_of_equal_orbitals():
    """An empty band is given the energy of a pair of another character, by hand. H of any combinations of the three, with any
    phase of every orbital, is the same operator."""
    mf, d, _ = solved(ROW)
    rng, n = np.random.default_rng(5), d.nocc[0]
    model = copy.copy(mf)
    model.mo_energy = np.array(mf.mo_energy)
    model.mo_energy[1, n + 2] = model.mo_energy[1, n]
    other = copy.copy(model)
    turn = np.array([np.diag(np.exp(2j * np.pi * rng.random(d.nmo))) for _ in range(d.nkpts)])
    three, mix = [n, n + 1, n + 2], np.eye(d.nmo, dtype=complex)
    mix[np.ix_(three, three)] = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))[0]
    turn[1] = turn[1] @ mix
    other.mo_coeff = np.asarray(mf.mo_coeff) @ turn
    assert [(k, list(at)) for k, at in qph.equal_levels(model.mo_energy) if k == 1].count((1, three)) == 1
    H = [qph.quasiparticle_hamiltonian(m, exxdiv='ewald', npoints=ALPHA * d.nmo, ntau=18) for m in (model, other)]
    want = adjoint(turn) @ H[0].matrix @ turn
    split = np.ptp(H[0].energies[1, three]) * MEV
    change = turn @ (H[1].matrix - want) @ adjoint(turn) + (H[1].mu - H[0].mu) * np.eye(d.nmo)
    between_bands, levels = left_over(change, model.mo_energy, *H)
    print(f'the levels are {split:.0f} meV apart; H moves by {between_bands:.1e} meV between bands, the levels by {levels:.2f} of their spread')
    assert split > 20.0
    assert between_bands < 1e-4 and levels < 3.0


def test_h_at_minus_k_is_the_complex_conjugate():
    h, cell = crystal(), solved(ROW)[0].cell
    ao = h.in_ao()
    scaled = cell.get_scaled_kpts(solved(ROW)[0].kpts)
    minus = [next(j for j, b in enumerate(scaled) if np.abs(a + b - np.round(a + b)).max() < 1e-9) for a in scaled]
    assert minus == [0, 2, 1]
    change = adjoint(h.mo_coeff) @ (ao[minus].conj() - ao) @ h.mo_coeff
    between_bands, levels = left_over(change, solved(ROW)[0].mo_energy, h, dataclasses.replace(h, continuation=h.continuation[minus]))
    print(f'H(-k) - H(k)^*: {between_bands:.1e} meV between bands, {levels:.2f} of the spread of the levels')
    assert between_bands < 1e-4 and levels < 3.0
    assert np.abs(ao[1] - ao[2]).max() * MEV > 10.0
    back = adjoint(h.mo_coeff) @ ao @ h.mo_coeff
    assert np.abs(back - h.matrix).max() < 1e-9


def test_the_mean_field_in_the_atomic_orbitals():
    mf, d, _ = solved(ROW)
    diagonal = np.array([np.diag(e) for e in d.mo_energy])
    assert np.abs(qph.ao_operator(diagonal, mf.mo_coeff, mf.get_ovlp()) - mf.get_fock()).max() < 1e-5


# --- a metal -----------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def metal():
    mf = aluminium()
    return qph.quasiparticle_hamiltonian(mf, exchange_minus_vxc=pse.exchange_minus_vxc_matrix(mf), alpha=ALPHA)


def test_h_of_a_metal_holds_a_quasiparticle_of_weight_above_one(monkeypatch):
    """The matrix has the level that `quasiparticle_levels` gives, and nothing says that it has no quasiparticle."""
    mf, x = aluminium(), pse.exchange_minus_vxc_matrix(aluminium())
    build = swapped(ROUTES['thc'], 3, 0, 0, OUTER, (x.value[0, 0, 0] - x.shift[0, 0, 0]).real, above_one)
    monkeypatch.setitem(ROUTES, 'thc', build)
    h = qph.quasiparticle_hamiltonian(mf, exchange_minus_vxc=x, alpha=8)
    own = pse.ExchangeCorrection(np.einsum('knn->kn', x.value).real, np.einsum('knn->kn', x.shift).real, x.exxdiv)
    want = quasiparticle_levels(mf, {0: [0]}, exchange_minus_vxc=own, alpha=8)
    assert h.weights[0, 0] > 1.0 and abs(h.energies[0, 0] - want.energies[0]) * MEV < 0.1
    assert abs(h.matrix[0, 0, 0] - h.energies[0, 0]) < 1e-10
    said = [entry['message'] for entry in h.numerical_flags if entry['flag'] == 'pbc_qp_hamiltonian']
    assert not any('level 0 at k-point 0,' in text for text in said)


def test_the_levels_of_a_metal_are_those_of_its_fermi_level():
    mf, h = aluminium(), metal()
    e = np.asarray(mf.mo_energy)
    states = {k: list(range(e.shape[1])) for k in range(len(e))}
    want = quasiparticle_levels(mf, states, alpha=ALPHA)
    levels, weights = want.energies.reshape(e.shape), want.weights.reshape(e.shape)
    good = weights > 0.5
    assert good.sum() > e.size // 2 and abs(h.mu - want.mu) * MEV < 0.01
    assert np.abs((h.energies - levels)[good]).max() * MEV < 0.1
    assert h.mu_mean_field == want.mu_mean_field
    assert np.abs(h.matrix[:, between(e.shape[1])]).max() * MEV > 100.0
    assert h.spread.max() * MEV < 1.0


def test_a_constant_drops_out_of_h():
    mf, h = aluminium(), metal()
    x = pse.exchange_minus_vxc_matrix(mf)
    moved = qph.quasiparticle_hamiltonian(mf, exchange_minus_vxc=x + 0.2 * np.eye(x.value.shape[1]), alpha=ALPHA)
    print(f'mu moves by {moved.mu - h.mu:.8f} Ha, H by {np.abs(moved.matrix - h.matrix).max():.1e}')
    assert moved.mu - h.mu == pytest.approx(0.2, abs=1e-6)
    assert np.abs(moved.matrix - h.matrix).max() < 1e-6


def test_levels_without_a_quasiparticle_are_named():
    h = metal()
    said = [entry['message'] for entry in h.numerical_flags if entry['flag'] == 'pbc_qp_hamiltonian']
    lost = np.argwhere(h.weights < 0.5)
    assert len(said) == 1 and len(lost) and np.isfinite(h.energies).all()
    assert all(f'level {n} at k-point {k},' in said[0] for k, n in lost)


# --- one build ---------------------------------------------------------------

@pytest.mark.parametrize('case', ['metal', 'gap', 'driver'])
def test_one_evaluation_makes_one_build(case, monkeypatch):
    """One screened interaction for each transfer, and one lattice transform for each point in time and branch of G."""
    counts = dict(screened=0, transforms=0)
    inside = {}
    for name, key in (('screened_interaction_tilde_q', 'screened'), ('polarizability_tau_all_q_fft', 'transforms')):
        def counted(*args, real=getattr(gw, name), key=key):
            counts[key] += 1
            return real(*args)
        monkeypatch.setattr(gw, name, counted)

    def grid(*args, real=gw.minimax_transform_weights, **kw):
        inside['ntau'] = len(args[1])
        return real(*args, **kw)
    monkeypatch.setattr(gw, 'minimax_transform_weights', grid)
    if case == 'metal':
        mf = aluminium()
        real = gw.green_function_tau_matsubara
        points = []
        monkeypatch.setattr(gw, 'green_function_tau_matsubara', lambda *args: points.append(args[3]) or real(*args))
        qph.quasiparticle_hamiltonian(mf, alpha=8)
        assert counts == dict(screened=5, transforms=len(points)) and len(set(points)) == len(points)
        return
    mf, d, _ = solved(ROW)
    if case == 'gap':
        qph.quasiparticle_hamiltonian(mf, exxdiv='ewald', npoints=8 * d.nmo, ntau=12)
    else:
        gw.qp_energy_thc(d.cell, mf, 8 * d.nmo, states=[2, 3, 4, 5], ntau=12, exxdiv='ewald')
    assert inside['ntau'] == 12 and counts == dict(screened=3, transforms=2 * 12)


# --- refusals ----------------------------------------------------------------

def test_what_is_refused():
    mf, d, _ = solved(ROW)
    run = qph.quasiparticle_hamiltonian
    with pytest.raises(ValueError, match='not in the gap'):
        run(mf, exxdiv='ewald', mu=d.mo_energy.max())
    with pytest.raises(ValueError, match='between all bands'):
        run(mf, exchange_minus_vxc=pse.get_exchange_minus_vxc(mf, 'ewald'))
    with pytest.raises(ValueError, match='has its own already'):
        run(mf, exchange_minus_vxc=pse.exchange_minus_vxc_matrix(mf, 'ewald'), exxdiv='ewald')
    with pytest.raises(ValueError, match='head'):
        run(mf, head=True)
    with pytest.raises(ValueError, match='route'):
        run(mf, route='other')
    with pytest.raises(ValueError, match='metal slab'):
        run(aluminium(), head=True)
    bare = copy.copy(aluminium())
    bare.sigma = None
    with pytest.raises(ValueError, match='Fermi smearing'):
        run(bare)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-s']))
