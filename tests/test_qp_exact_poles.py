"""The quasiparticle schemes on the exact poles of the direct RPA
(`gradients.gwbse.qp_exact_poles`, `QPNumerics.exact_poles`).

cc-pVDZ, PBE0 on a density-fitted mean field, the density-fitted factor.

  * every element is the dense quasi-boson route's: roots, pole strengths and
    couplings at mid-gap on the same factor (water);
  * the adjoints of values and slopes of diagonal and off-diagonal elements,
    of roots and of an element at mid-gap are directional finite differences
    in the orbital energies and the factor (water, from the core to the
    highest virtual; N2, whose RPA energies are pairwise degenerate, next to
    the gap);
  * the total force of the three schemes, with the explicit set and with every
    orbital, is the four-point difference of the total energy (water;
    formaldehyde with switched pairs and orbitals outside the set; HCN, a
    linear molecule);
  * with every orbital the surface is the dense quasi-boson surface, energy
    and force, in the three schemes;
  * on an explicit set the diagonal scheme is the contour deformation with
    explicit residues, to that route's quadrature;
  * a second force from one forward is the force on its own, a chain read back
    from its record has the same excitation energy, and a refrozen surface
    stands on the exact poles too, close to the one it replaces (water);
  * separable factors, an environment, several ranks, a second stand-in for
    the pole model, a single level and the analytic Hessian are refused.
"""
import numpy as np
import pytest

from src.Base.declaration import Excitation, GroundState, QPStates
from src.Base.numerics.constants import (BOHR_TO_ANGSTROM, QP_SWITCH,
                                         QP_WINDOW_Z_MIN)
from src.Base.numerics.numerics import Numerics
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.environments.environment import PointCharges
from src.SingleReference.GW.quasi_boson import QPqb
from src.gradients.gwbse import qp_elements
from src.gradients.gwbse.dense_surfaces import DenseBSESurface
from src.SingleReference.GW.qp_energy import calc_qp_energy
from src.gradients.gwbse.qp_elements import (ElementAdjoint,
                                             element_set_gradient)
from src.gradients.gwbse.qp_exact_poles import EXACT_POLES, ExactPoles
from src.gradients.gwbse.surface_factory import potential_energy_surface
from src.gradients.surface import driven_chain
from tests.molecules import WATER
from tests.test_df_excited_state import SAME_SURFACE_BAR, factory
from tests.test_df_factorization import FORMALDEHYDE, STEP, molecule
from tests.test_qp_zero_frequency import case, four_point, on_factor

RULE = Numerics().qp.ks_block
N2 = 'N 0 0 0; N 0 0 1.10'
HCN = 'H 0 0 -1.07; C 0 0 0; N 0 0 1.18'
SCHEMES = {
    'diagonal': {'hamiltonian': False, 'switch': None},
    'A_sw': {'hamiltonian': True, 'switch': QP_SWITCH},
    'full': {'hamiltonian': True, 'switch': None, 'offdiagonal': True}}
SETS = {'explicit': 'admitted', 'every': 'all', 'valence': 'valence'}
#: Ha/Bohr, the bar of the pole model's own force on these molecules
GRADIENT_BAR = 1e-7


def tape_of(handle, eps, nocc, states):
    return ExactPoles().tape(handle, eps, nocc, RULE, states)


def test_the_elements_are_the_dense_quasi_boson_ones():
    handle, _, eps, nocc, _ = case(WATER, 'df')
    norb = len(eps)
    eri = np.einsum('Ppq,Prs->pqrs', handle.B, handle.B, optimize=True)
    dense = QPqb(eps, eri, nocc)
    everything = np.arange(norb)
    out = {}
    roots, *_ = element_set_gradient(
        handle, None, eps, nocc, everything, np.zeros(norb),
        source=ExactPoles(), rule=RULE, xc_correction=0.0, route_out=out,
        every=True)
    expected = [dense.quasiparticle_root(p) for p in everything]
    assert np.abs(roots - [w for w, _ in expected]).max() < 1e-9
    assert np.abs([out['weights'][p] - z for p, (_, z) in
                   zip(everything, expected)]).max() < 1e-8
    tape = out['tape']
    sign = np.where(everything < nocc, -1.0, 1.0)[:, None]
    f = 1.0 / (tape.mu - eps[:, None] - sign * dense.qb.omega)
    middle = np.einsum('psS,sS,qsS->pq', dense.Wnu, f, dense.Wnu,
                       optimize=True)
    assert np.abs(tape.middle - middle).max() < 1e-9
    element = tape.element(nocc - 1, nocc - 2)
    assert abs(element.at_mid_gap() - middle[nocc - 1, nocc - 2]) < 1e-9


@pytest.mark.parametrize('atom', [WATER, N2], ids=['water', 'N2'])
def test_the_adjoints_are_directional_differences(atom):
    handle, _, eps, nocc, _ = case(atom, 'df')
    # N2: the orbitals next to the gap, whose roots no small step exchanges
    states = (np.array([0, nocc - 2, nocc - 1, nocc, len(eps) - 1])
              if atom is WATER else np.arange(nocc - 3, nocc + 2))
    weights = np.array([0.5, -0.8, 0.3, 1.1, -0.6])
    # fixed frequencies between the levels of the gap, clear of every pole
    mu = tape_of(handle, eps, nocc, states).mu
    asked = [(nocc - 1, nocc - 1, [(mu + 0.03, 0.7, 0.4)]),
             (nocc - 2, nocc - 1, [(mu - 0.02, -0.5, 0.9)]),
             (nocc, nocc, [(mu, 0.2, -0.3)])]
    middle, seed = (nocc, nocc + 1), 0.6

    def value(handle, eps):
        out = {}
        roots, *_ = element_set_gradient(
            handle, None, eps, nocc, states, weights, source=ExactPoles(),
            rule=RULE, xc_correction=0.0, route_out=out, every=True)
        tape, total = out['tape'], float(weights @ roots)
        for p, q, terms in asked:
            s = tape.element(p, q)
            total += sum(g * s.value(w) + h * s.slope(w)
                         for w, g, h in terms)
        return total + seed * tape.middle[middle]

    pairs = []
    for p, q, terms in asked:
        adj = ElementAdjoint(p, q)
        adj.add(0, tape_of(handle, eps, nocc, states).element(p, q)
                .adjoint(terms))
        pairs.append((0, 0, adj))
    adj = ElementAdjoint(*middle)
    adj.add(0, ExactPoles().tape(handle, eps, nocc, RULE, states)
            .mid_gap_adjoint(seed))
    pairs.append((0, 0, adj))
    _, eps_bar, b_bar, d_bar = element_set_gradient(
        handle, None, eps, nocc, states, weights, source=ExactPoles(),
        rule=RULE, xc_correction=0.0, route_out={}, every=True, pairs=pairs)
    assert d_bar is None
    rng = np.random.default_rng(3)
    de = rng.normal(size=len(eps)) * 0.1
    db = rng.normal(size=handle.B.shape) * np.abs(handle.B)
    db = db + db.transpose(0, 2, 1)
    for name, fd, analytic in (
            ('eps', four_point(lambda t: value(handle, eps + t * de), 1e-3),
             eps_bar @ de),
            ('B', four_point(lambda t: value(
                on_factor(handle, handle.B + t * db), eps), 1e-3),
             np.sum(b_bar * db))):
        print(f'\n{name}: {analytic:.10f} against {fd:.10f}')
        assert abs(fd - analytic) < 1e-6 * max(1.0, abs(fd)), name


def surface(scheme, states, atom=WATER, chi0='imagfrequency', **qp):
    mol = molecule(atom)
    qp = {**SCHEMES[scheme], 'outside_scissor': 'curve', 'exact_poles': True,
          **qp}
    return mol, potential_energy_surface(
        mol, factory, mf=factory(mol), ground_state=GroundState('dft', 'pbe0'),
        excitation=Excitation('singlet', kernel='bse-tda'), chi0=chi0,
        factorization='df', residues=qp.pop('residue_route', 'sop'),
        qp_states=QPStates(SETS[states]), numerics=Numerics(qp=qp))


def assert_difference(atom, s, mol, moves):
    grad, energy, _ = s.total_gradient(mol)
    worst = 0.0
    for ia, x in moves:
        fd = four_point(lambda t: s.total_energy(molecule(
            atom, (ia, x, t * BOHR_TO_ANGSTROM))), STEP / BOHR_TO_ANGSTROM)
        worst = max(worst, abs(grad[ia, x] - fd))
    print(f'\nE {energy:.10f}; max |analytic - FD| {worst:.2e}, '
          f'max |force| {np.abs(grad).max():.2e}')
    assert worst <= GRADIENT_BAR
    assert np.abs(grad.sum(axis=0)).max() <= 1e-6


@pytest.mark.parametrize('states', SETS)
@pytest.mark.parametrize('scheme', SCHEMES)
def test_total_gradient_is_its_difference(scheme, states):
    mol, s = surface(scheme, states)
    assert_difference(WATER, s, mol, ((0, 2), (1, 1), (1, 2)))


@pytest.mark.parametrize('scheme', SCHEMES)
def test_a_declared_set_beyond_the_pole_model(monkeypatch, scheme):
    """The valence set of water holds O 2s, more than a gap below the HOMO,
    where the pole model is refused. Its largest root on the exact poles
    carries less than half of the weight, so it keeps a frozen shift; counted
    as a quasiparticle, by a bound below its Z, it is solved."""
    mol, s = surface(scheme, 'valence')
    s.total_energy(mol)
    chain = driven_chain(s)
    assert 1 in chain.resolved.qp_set
    assert chain.qp_diagnostics['routes'][1] == 'scissor'
    assert 1 in chain.resolved.scissor_map

    monkeypatch.setattr(qp_elements, 'quasiparticle_weight',
                        lambda z, z_max=1.0: 0.1 < z <= z_max)
    mol, s = surface(scheme, 'valence')
    s.total_energy(mol)
    chain = driven_chain(s)
    assert chain.qp_diagnostics['routes'][1] == 'sop'
    assert 0.1 < chain.qp_diagnostics['z'][1] <= QP_WINDOW_Z_MIN


@pytest.mark.parametrize('scheme', SCHEMES)
def test_the_force_with_switched_pairs_and_an_outside_curve(scheme):
    mol, s = surface(scheme, 'explicit', FORMALDEHYDE)
    assert_difference(FORMALDEHYDE, s, mol, ((0, 2), (1, 2), (2, 1)))
    chain = driven_chain(s)
    assert 0 < len(chain.resolved.qp_set) < mol.nao
    if scheme == 'A_sw':
        # blended between 0 and 1, where the switch itself moves
        print(chain.qp_switch_links)
        assert any(0.0 < link['s'] < 1.0 for link in chain.qp_switch_links)


def test_the_force_on_a_linear_molecule():
    """Degenerate orbitals and RPA energies, along the axis and off it."""
    mol, s = surface('A_sw', 'explicit', HCN)
    assert_difference(HCN, s, mol, ((1, 2), (2, 2), (0, 0)))


@pytest.mark.parametrize('scheme', SCHEMES)
def test_every_orbital_is_the_dense_surface(scheme):
    mol, s = surface(scheme, 'every')
    dense = DenseBSESurface(
        mol, 'BSEtda@GW', state=0, qp_orbs=range(mol.nao), scf=factory,
        auxbasis='cc-pvdz-ri', numerics=Numerics(), ground='dft',
        qp_mode=scheme)
    # the reference, then a displaced geometry on what it froze; a step short
    # enough that the highest virtuals, spread over many poles, keep their roots
    for at in (mol, molecule(WATER, (1, 2, STEP))):
        grad, energy, _ = s.total_gradient(at)
        dense_grad, dense_energy, *_ = dense.total_gradient(at)
        print(f'\n{scheme}: E {energy:.10f} against {dense_energy:.10f}, '
              f'force {np.abs(grad - dense_grad).max():.2e}')
        assert abs(energy - dense_energy) < 1e-8
        assert np.abs(grad - dense_grad).max() < 1e-7


def test_the_diagonal_scheme_is_the_explicit_residues():
    mol, exact = surface('diagonal', 'explicit', FORMALDEHYDE)
    _, contour = surface('diagonal', 'explicit', FORMALDEHYDE,
                         residue_route='explicit', exact_poles=False)
    a, b = exact.total_energy(mol), contour.total_energy(mol)
    sets = [[int(p) for p in driven_chain(s).resolved.qp_set]
            for s in (exact, contour)]
    print(f'\n{a:.10f} against {b:.10f}, {sets}')
    assert sets[0] == sets[1]
    # the contour's quadrature leaves about 1e-6 Ha in a level
    assert abs(a - b) < 5e-6


def test_a_second_force_reads_the_poles_of_the_first():
    mol, s = surface('A_sw', 'explicit')
    s.total_energy(mol)
    chain = driven_chain(s)
    mf = chain.mean_field(mol, None)[1]

    def forces(*roots):
        chain.evaluations.clear()       # the energy's forward is held
        shared, solution = chain.follower.forward(mol, mf)
        try:
            return [chain.reverse.root_gradient(
                shared, solution, n, release_tape=False)[0] for n in roots]
        finally:
            shared.release()
    assert np.abs(forces(0, 1)[1] - forces(1)[0]).max() < 1e-10


def test_a_record_and_a_refreeze_stay_on_the_exact_poles():
    mol, s = surface('A_sw', 'explicit')
    chain = driven_chain(s)
    omega = chain.excitation(mol)
    back = type(chain).from_record(chain.to_record(), mol, factory)
    assert back.sigma_source is chain.sigma_source is EXACT_POLES
    # a second solve of the mean field, the same surface to rounding
    assert abs(back.excitation(mol) - omega) < SAME_SURFACE_BAR
    moved = molecule(WATER, (1, 2, 0.02))
    fresh = s.refreeze(moved)
    assert driven_chain(fresh).sigma_source is EXACT_POLES
    jump = fresh.total_energy(moved) - s.total_energy(moved)
    print(f'\nrefrozen {jump:+.2e} Ha')
    assert abs(jump) < 1e-4


def test_the_switch_is_part_of_the_identity():
    default, exact = Numerics(), Numerics(qp={'exact_poles': True})
    assert exact.identity() != default.identity()
    assert Numerics(qp={'exact_poles': False}).identity() == default.identity()


def test_calc_qp_energy_refuses_the_setting():
    with pytest.raises(ValueError, match='exact_poles'):
        calc_qp_energy(factory(molecule(WATER)), mode='space-time',
                       state='homo', numerics=Numerics(qp={'exact_poles': True}))


def test_what_it_cannot_do_is_refused():
    with pytest.raises(ValueError, match='name one'):
        Numerics(qp={'exact_poles': True, 'continued_points': 16})
    with pytest.raises(ValueError, match='exact_poles replaces'):
        Numerics(qp={'exact_poles': True, 'residue_route': 'explicit',
                     **SCHEMES['diagonal']})
    mol = molecule(WATER)
    common = dict(ground_state=GroundState('dft', 'pbe0'),
                  excitation=Excitation('singlet', kernel='bse-tda'),
                  numerics=Numerics(qp={'exact_poles': True}))
    with pytest.raises(ValueError, match="factorization='df'"):
        potential_energy_surface(mol, factory, chi0='space-time',
                                 factorization='isdf', **common)
    charges = PointCharges(np.array([[0.0, 0.0, 9.0]]), np.array([0.1]))
    with pytest.raises(NotImplementedError, match='gas phase'):
        potential_energy_surface(mol, factory, chi0='space-time',
                                 factorization='df', environment=charges,
                                 **common)
    handle, d, eps, nocc, _ = case(WATER, 'isdf')
    with pytest.raises(ValueError, match='density-fitted'):
        element_set_gradient(handle, d, eps, nocc, [nocc], [1.0],
                             source=ExactPoles(), rule=RULE,
                             xc_correction=0.0, route_out={})
    handle, _, eps, nocc, _ = case(WATER, 'df')

    def ranked(comm):
        with pytest.raises(ValueError, match='one rank'):
            element_set_gradient(handle, None, eps, nocc, [nocc], [1.0],
                                 source=ExactPoles(), rule=RULE,
                                 xc_correction=0.0, route_out={}, comm=comm)
        return True
    assert all(run_simulated(ranked, 2))


def test_a_single_level_and_the_hessian_are_refused():
    _, s = surface('diagonal', 'explicit')
    chain = driven_chain(s)
    for call in (chain.quasiparticle, chain.quasiparticle_gradient):
        with pytest.raises(NotImplementedError, match='exact_poles'):
            call()
    direction = np.zeros((9, 1))
    direction[2, 0] = 1.0
    with pytest.raises(NotImplementedError, match='exact_poles'):
        s.hessian_vectors(direction)
