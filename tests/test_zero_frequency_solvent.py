"""The quasiparticle Hamiltonian at zero imaginary frequency
(`gradients.gwbse.qp_zero_frequency`) in a polarizable continuum.

Water and formaldehyde, cc-pVDZ, on the G1 separable factors.

  * chain in a continuum (the reaction field dresses the interaction): the
    self-energy keeps the bare interaction, and the forward's Hamiltonian is
    the one of the bare factors plus Eq. (18) and, by the switch of their
    gap, its elements between near-degenerate orbitals; ammonia's levels do
    not depend on how its occupied e pair is rotated (a three-fold axis; a
    four-fold one is outside the claim, `qp_zero_frequency`); the total gradient
    of S1 and T1 is the central
    difference of the total energy, the cavity moving with the atoms, in the
    optical continuum and in the split equilibrium, Tamm-Dancoff and full
    BSE, also with the switch opened over the valence orbitals and in
    ammonia bent off its C3v kink, and in the gas phase at C3v itself; two
    and three ranks reproduce one; each tau point's self-energy is built once;
  * the solvation loop (scheme B, the production solvent scheme): Eq. (18) is
    zero there; the relaxed density is the derivative of the energy with
    respect to a field, and the force that of G_eq; two and three simulated
    ranks reproduce one rank;
  * the solvent shift of formaldehyde's S1 in water is close to the default
    quasiparticle scheme's;
  * a scheme-B state of S2 rebuilt at its nuclei keeps its root by overlap;
  * a photophysics run in scheme-b-eq walks S1 to a converged minimum and its
    refreeze, and keeps no quasiparticle set, since the scheme has none.

Run: python -m pytest tests/test_zero_frequency_solvent.py
"""
import copy

import numpy as np
import pytest

from src.Base.declaration import Excitation, GroundState
from src.Base.factorization.ao_product_fit import release_geometries
from src.Base.numerics.constants import BOHR_TO_ANGSTROM, HARTREE_TO_MEV
from src.Base.numerics.numerics import (QP_SCHEME_LINEARIZED, QP_SCHEME_STATIC,
                                        Numerics)
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.environments import solvation_loop as sl
from src.environments.environment import solvent_scheme
from src.environments.reaction_field import ContinuumField
from src.environments.solvent_screening import SolventScreening
from src.gradients.gwbse.qp_ks_block import ks_gap_weight
from src.gradients.gwbse.surface_factory import potential_energy_surface
from src.gradients.surface import driven_chain
from src.SingleReference.GW import imaginary_time as it
from src.SingleReference.GW.reaction_field import (offdiagonal_reaction_field,
                                                   pair_densities)
from src.photophysics.stages import run_tadf
from src.photophysics.store import Store
from tests import test_gwbse_solvation_loop as loop_tests
from tests.adc_common import FD_STEP_SOLVATION, central, five_point
from tests.isdf_test_grid import g1
from tests.molecules import WATER
from tests.photophysics_cases import (SCHEME_B_RUN, WATER_AUG, declaration,
                                      run_of)
from tests.test_df_excited_state import factory
from tests.test_df_factorization import FORMALDEHYDE, STEP, molecule
from tests.threads_helper import one_blas_thread

#: C3v ammonia, Angstrom: its e pairs are degenerate
AMMONIA = ('N 0 0 0.1000; H 0 0.9400 -0.2800; H 0.81406388 -0.4700 -0.2800; '
           'H -0.81406388 -0.4700 -0.2800')
#: the same with one H moved by 0.03 Angstrom: its occupied e pair is split by
#: about 4 mHa, on the slope of the switch, and the lowest virtual one by less
#: than its lower end. At C3v the energy has a kink (`qp_zero_frequency`)
AMMONIA_BENT = AMMONIA.replace('H 0 0.9400 -0.2800', 'H 0 0.9400 -0.2500')
#: Ha: a switch that couples many pairs of water, some of them on its slope
OPEN = (0.05, 0.6)
SCHEMES = {'static': QP_SCHEME_STATIC, 'linearized': QP_SCHEME_LINEARIZED}
#: Ha/Bohr: the bar of the gas-phase gradient (`test_qp_zero_frequency`)
GRADIENT_BAR = 2e-6
#: Ha and Ha/Bohr: one rank against several, whose sums are associated
#: otherwise (the bars of `test_gwbse_solvation_loop` on scheme D, off the
#: recording BLAS)
RANK_BAR = 1e-9
#: meV: the two quasiparticle schemes' solvent shifts of one state
SHIFT_BAR = 50.0


def continuum(mol, kind):
    """Water's continuum: 'optical' (the fast response alone) or 'split'
    (the split equilibrium of Duchemin et al.); 'gas' is none."""
    if kind == 'gas':
        return None
    optical = SolventScreening(mol, solvent='water')
    return optical if kind == 'optical' else solvent_scheme(optical, 'duchemin')


def surface(atom, kind, scheme='linearized', spin='singlet', kernel='bse-tda',
            **qp):
    mol = molecule(atom)
    return mol, potential_energy_surface(
        mol, factory, ground_state=GroundState('dft', 'pbe0'),
        excitation=Excitation(spin, kernel=kernel), chi0='space-time',
        factorization='isdf', residues=SCHEMES[scheme]['residue_route'],
        environment=continuum(mol, kind),
        numerics=Numerics(qp=dict(SCHEMES[scheme], **qp),
                          isdf={'counts': g1(mol)}))


@pytest.mark.parametrize('atom,kind,scheme,spin,kernel,qp', [
    (WATER, 'optical', 'linearized', 'singlet', 'bse-tda', {}),
    (WATER, 'split', 'linearized', 'singlet', 'bse-tda', {}),
    (WATER, 'split', 'linearized', 'triplet', 'bse-tda', {}),
    (WATER, 'split', 'linearized', 'triplet', 'bse-tda', {'ks_block': OPEN}),
    (AMMONIA_BENT, 'split', 'linearized', 'singlet', 'bse-tda', {}),
    (AMMONIA, 'gas', 'linearized', 'singlet', 'bse-tda', {}),
    (WATER, 'split', 'static', 'singlet', 'bse-tda', {}),
    (FORMALDEHYDE, 'split', 'linearized', 'singlet', 'bse', {})],
    ids=['optical', 'split', 'triplet', 'open-switch', 'ammonia-bent',
         'ammonia-gas', 'static', 'formaldehyde-full'])
def test_total_gradient_is_its_central_difference(atom, kind, scheme, spin,
                                                  kernel, qp):
    mol, s = surface(atom, kind, scheme, spin, kernel, **qp)
    grad, energy, _ = s.total_gradient(mol)
    # half the step where the switch bends the energy within a full one
    step = STEP / 2 if atom == AMMONIA_BENT else STEP
    fd = np.zeros_like(grad)
    for ia in range(mol.natm):
        for x in range(3):
            plus = s.total_energy(molecule(atom, (ia, x, step)))
            minus = s.total_energy(molecule(atom, (ia, x, -step)))
            fd[ia, x] = (plus - minus) / (2.0 * step / BOHR_TO_ANGSTROM)
    worst = np.abs(grad - fd).max()
    print(f'\nE {energy:.10f}; max |analytic - FD| {worst:.2e}, '
          f'max |force| {np.abs(grad).max():.2e}')
    assert worst <= GRADIENT_BAR
    assert np.abs(grad.sum(axis=0)).max() <= 1e-6


def test_the_reaction_field_is_added_to_the_bare_hamiltonian():
    """The forward's levels less Eq. (18) are those of the self-energy on the
    bare factor; its off-diagonal elements are the pairs' formula on the
    split's static factor and the bare one, times the switch of the gap; one
    self-energy build per tau point."""
    mol, s = surface(WATER, 'split', ks_block=OPEN)
    chain = driven_chain(s)
    mol, mf = chain.mean_field(mol)
    log = it.counting_sigma_builds()
    shared = chain.follower.shared_forward(mol, mf)
    builds = sorted(k for _, k in log)
    it.stop_counting_sigma_builds()
    assert builds == list(range(len(chain.conventions.zero_frequency.tau)))
    nocc = chain.nocc
    # both edges move into the gap
    assert shared.shift[nocc - 1] > 0.0 > shared.shift[nocc]
    eps_qp, qp_h, _ = chain.quasiparticles.zero_frequency_solve(
        mf, shared.x_mo, shared.d_bare, shared.eps)
    assert np.abs(shared.eps_qp - eps_qp - shared.shift).max() < 1e-12
    off = shared.qp_h.h - qp_h.h
    pairs = [(p, q) for p in range(len(off)) for q in range(p + 1, len(off))
             if (p < nocc) == (q < nocc)]
    want = offdiagonal_reaction_field(
        shared.screening, [pair_densities(shared.x_mo, d, pairs)
                           for d in (shared.split.d, shared.d_bare)],
        pairs, nocc)
    want = want * [ks_gap_weight(shared.eps[p] - shared.eps[q], *OPEN)[0]
                   for p, q in pairs]
    p, q = np.array(pairs).T
    assert np.abs(want).max() > 1e-5
    assert np.abs(off[p, q] - want).max() < 1e-12
    assert not off[:nocc, nocc:].any()


def test_the_levels_do_not_depend_on_how_a_degenerate_pair_is_rotated():
    """Ammonia's occupied e pair rotated into itself in the mean field: the
    eigenvalues of both blocks stay, in the continuum as in the gas phase.
    With every pair coupled by the reaction field they would not: its element
    between an e and an a1 orbital goes as cos(3 theta). The element within
    the pair vanishes by symmetry here, so this does not test it."""
    mol, s = surface(AMMONIA, 'split')
    chain = driven_chain(s)
    mol, mf = chain.mean_field(mol)
    nocc = chain.nocc
    # degenerate up to the exchange-correlation grid, far inside the switch
    assert abs(mf.mo_energy[3] - mf.mo_energy[2]) < 1e-4

    def levels(theta):
        rotated = copy.copy(mf)
        rotated.mo_coeff = np.array(mf.mo_coeff)
        rotated.mo_energy = np.array(mf.mo_energy)
        rotated.mo_energy[2:4] = mf.mo_energy[2:4].mean()
        c, t = np.cos(theta), np.sin(theta)
        rotated.mo_coeff[:, 2:4] = mf.mo_coeff[:, 2:4] @ [[c, -t], [t, c]]
        shared = chain.follower.shared_forward(mol, rotated)
        h = np.diag(shared.eps_qp) + shared.qp_h.h
        return np.concatenate([np.linalg.eigvalsh(h[:nocc, :nocc]),
                               np.linalg.eigvalsh(h[nocc:, nocc:])])
    reference = levels(0.0)
    for theta in (0.3, 0.9):
        moved = np.abs(levels(theta) - reference).max()
        print(f'\ntheta {theta}: {moved:.1e} Ha')
        # the G1 grid does not hold the three-fold axis exactly
        assert moved < 1e-5


def _chain_on_rank(comm):
    mol, s = surface(WATER, 'split', ks_block=OPEN)
    grad, energy, _ = s.total_gradient(mol)
    return energy, grad


def test_ranks_reproduce_one_rank_in_the_chain_s_continuum():
    """With the reaction field between two orbitals at work (the open
    switch), so its rows over the ranks count."""
    release_geometries([])      # as in `test_ranks_reproduce_one_rank`
    with one_blas_thread():
        energy, force = _chain_on_rank(None)
        runs = {n: run_simulated(_chain_on_rank, n) for n in (2, 3)}
    for n, out in runs.items():
        for e, f in out:
            assert e == out[0][0] and np.array_equal(f, out[0][1])
        gaps = abs(out[0][0] - energy), np.abs(out[0][1] - force).max()
        print(f'\n{n} ranks against one: {gaps[0]:.1e} Ha, {gaps[1]:.1e} '
              'Ha/Bohr')
        assert gaps[0] < RANK_BAR and gaps[1] < 1e-8


# ------------------------------------------------------ the solvation loop
def loop_state(mol, kind, tda=True):
    num = Numerics(bse={'solver': 'dense'}, isdf={'counts': g1(mol)},
                   qp=QP_SCHEME_LINEARIZED,
                   solvent={'loop_tol_q': 1e-10, 'loop_tol_energy': 1e-12})
    return loop_tests.setup(mol, kind, xc='pbe0', num=num, tda=tda)


@pytest.mark.parametrize('kind,tda', [('singlet', True), ('triplet', True),
                                      ('singlet', False)])
def test_the_density_and_the_force_of_the_loop_are_derivatives(kind, tda):
    mol = loop_tests.molecule()
    field, state = loop_state(mol, kind, tda)
    r = loop_tests.loop(state, field)
    assert r.converged
    # the loop screens W and Eq. (18) with the bare interaction, so Eq. (18)
    # is zero; a triplet has no linear response, so its chain has no
    # continuum at all
    shared = state.chain.follower.forward(mol, state.mf)[0]
    if kind == 'triplet':
        assert shared.shift is None
    else:
        assert np.abs(shared.shift).max() < 1e-10
    h, e = field.operator(r.q)
    rz = mol.intor('int1e_r')[2]
    fd = five_point(lambda lam: state(h + lam * rz, e).energy)
    an = float(np.einsum('mn,mn', state(h, e).dm_eff, rz))
    print(f'\ndensity: analytic {an:.10f}, FD {fd:.10f}')
    assert abs(fd - an) < 2e-8
    force = sl.force(state, field, r)
    d = np.random.default_rng(17).standard_normal((mol.natm, 3))
    d /= np.linalg.norm(d)

    def G(shift):
        m = loop_tests.molecule(shift * d)
        f = ContinuumField.from_environment(loop_tests.screening(m))
        lr = f.transition_environment() if kind == 'singlet' else None
        out = loop_tests.loop(state.at(
            m, lambda mm: loop_tests.make_scf(mm, 'pbe0'), lr), f)
        assert out.converged
        return out.energy
    fd, an = central(G, FD_STEP_SOLVATION), float(np.sum(force * d))
    print(f'force: analytic {an:.9f}, FD {fd:.9f}')
    assert abs(fd - an) < 1e-6


def _on_rank(comm):
    """(G, force) of S1's loop on one rank, on its own molecule and state."""
    field, state = loop_state(loop_tests.molecule(), 'singlet')
    r = loop_tests.loop(state, field)
    return r.energy, sl.force(state, field, r)


def test_ranks_reproduce_one_rank():
    """The fits kept from the tests before are dropped first: one made at
    another BLAS thread count has other last bits, which the fit's derivative
    raises to a few 1e-9 Ha/Bohr, and one rank would read it where the ranks
    make their own."""
    release_geometries([])
    with one_blas_thread():
        energy, force = _on_rank(None)
        runs = {n: run_simulated(_on_rank, n) for n in (2, 3)}
    for n, out in runs.items():
        for e, f in out:
            assert e == out[0][0] and np.array_equal(f, out[0][1])
        gaps = abs(out[0][0] - energy), np.abs(out[0][1] - force).max()
        print(f'\n{n} ranks against one: {gaps[0]:.1e} Ha, {gaps[1]:.1e} '
              'Ha/Bohr')
        assert max(gaps) < RANK_BAR


def test_the_solvent_shift_is_close_to_the_default_scheme_s():
    """The vertical S1 of formaldehyde in the split equilibrium of water less
    the gas phase: both quasiparticle schemes take the same reaction field."""
    shifts = {}
    for name, qp in (('linearized', {'qp': QP_SCHEME_LINEARIZED}),
                     ('default', {})):
        mol = molecule(FORMALDEHYDE)
        gas, water = (potential_energy_surface(
            mol, factory, ground_state=GroundState('dft', 'pbe0'),
            excitation=Excitation('singlet', kernel='bse-tda'),
            environment=env,
            numerics=Numerics(isdf={'counts': g1(mol)}, **qp)).excitation(mol)
            for env in (None, continuum(mol, 'split')))
        shifts[name] = (water - gas) * HARTREE_TO_MEV
        print(f'\n{name}: gas {gas * HARTREE_TO_MEV:.1f} meV, shift '
              f'{shifts[name]:+.1f} meV')
    assert abs(shifts['linearized'] - shifts['default']) < SHIFT_BAR


def test_a_rebuilt_loop_state_keeps_the_second_singlet(tmp_path):
    """The run's own scheme-B state of S2: rebuilt at the same nuclei and in
    the same charges it follows, by overlap, the root it held, and gives its
    energy and density."""
    run = run_of(tmp_path, *SCHEME_B_RUN, *WATER_AUG, '--basis', 'cc-pvdz',
                 '--singlet', '2', '--residues', 'linearized',
                 '--no-qp-hamiltonian')
    mol = run.mol_in
    field = run.loop[0](mol)
    state = run.loop[1]('singlet')(mol, field)
    h, e = field.operator(1e-3 * np.cos(np.arange(field.nsites)))
    first = state(h, e)
    fresh = state.refrozen(mol, field.transition_environment())
    assert fresh._handover is not None
    again = fresh(h, e)
    assert fresh.chain is not state.chain
    assert state.followed_index() == fresh.followed_index() == 1
    assert abs(first.energy - again.energy) < 1e-8
    assert np.abs(first.dm_eff - again.dm_eff).max() < 1e-6


def test_a_scheme_b_walk_reaches_a_converged_minimum(tmp_path):
    d = declaration(*SCHEME_B_RUN, '--residues', 'linearized',
                    '--no-qp-hamiltonian')
    store = Store(tmp_path, d)
    s1 = run_tadf(d, store, max_memory=4000, stages=('s0', 'vert', 's1'))['s1']
    assert s1['converged'] is True
    assert s1['refreeze_converged'] is True
    assert not store.has('s0_qp_set')
