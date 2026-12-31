"""The fragment-partitioned BSE, Tamm-Dancoff and full, and the analytic
gradient of its diabatic matrix, against exact references.

An offset stacked ethylene dimer (4 A apart, slipped so that no symmetry makes
a term vanish by accident), cc-pVDZ, RHF, BSE@G0W0 on the ISDF/space-time chain,
singlet, quasiparticles on HOMO-1..LUMO+1 (`PINNED_SET`); one site state
per monomer unless stated. The Tamm-Dancoff gates come
first; the full-BSE ones repeat the decisive ones for the pencil form.

WHAT EACH GATE IS FOR:

- the localization is orthonormal and stationary, every local orbital sits on
  one fragment, and the diabatic matrix does not change when the local
  orbitals are rotated INSIDE a fragment: the diabats depend on the fragment
  subspaces only. That invariance is what lets the analytic gradient ignore
  the near-flat intra-fragment directions of the localization functional.
  It holds SIGNED, couplings included, and under a local orbital's sign
  flip too: the diabats' phase is their transition density's, which
  ethylene's pi* (equal and opposite coefficients on its two carbons) cannot
  flip.
- the partition is exact: Sigma and dSigma/dOmega equal a dense Feshbach
  oracle, the roots of A_eff(Omega) c = Omega c with complete Q equal the full
  TDA eigenvalues, and Z equals the exact P weight of the full eigenvector.
- the matrix-free ISDF action is the dense matrix, and the iterative path
  (Davidson, conjugate gradients) gives the dense path's partition.
- the ROOT gradient through the partition equals the supermolecular TDA root
  gradient. A root does not depend on the localization, so this gate tests the
  chain seed, the resolvent vectors and the diabat response without the
  orbital-rotation terms -- and checks that those terms vanish for it.
- each ELEMENT's gradient, projected on a random direction that distorts both
  monomers, equals the finite difference with relocalization at every
  displaced geometry. This is the gate for the canonical-gauge and the
  localization terms, which are several percent of the element's gradient
  here and which a root cannot see. Every element is compared signed, the
  couplings included: the diabats' phase (`partition.diabat_phase`) is
  the same in the analytic partition and in the finite difference's own.
- the same, in a field of fixed point charges, with both charge-transfer
  diabats explicit, for the dressed A_eff and the bare A_PP. The charges make
  the site-charge-transfer couplings and their localization terms large,
  which exposes an error in the localization response (a metric term
  counted twice shows in exactly those terms and nothing else).
- a charge-transfer diabat's SURFACE (ground state plus diabat), the object an
  optimizer relaxes, against a central difference of its own energy.
- the linear vibronic coupling model is the element gradients projected on
  the modes, symmetric in the two diabats.
- the iterative path (Davidson diabats, conjugate-gradient resolvent, MINRES
  responses) gives the dense path's gradient.
- TWO STATES IN ONE BLOCK, in both kernels: every element, including the
  coupling between the two states of a block, against finite differences.
  The diabats' rotation among themselves is part of the diabat response, and
  a single state per block cannot see it.

FULL BSE (the pencil K v = Omega S v, K = [[A, B], [B, A]], S = diag(1, -1)):

- the partition is exact: Sigma and dSigma/dOmega equal the dense oracle on
  the complement orthogonal in the metric, the roots of A_eff(Omega) with
  complete Q equal the full-BSE eigenvalues, and Z equals the exact P weight
  (X and Y alike) of the full eigenvector.
- the ISDF action is the dense [[A, B], [B, A]], and the iterative path
  ((A + B, A - B) Davidson diabats, conjugate-gradient resolvent, Newton on
  the pole guard) gives the dense partition.
- the root gradient through the partition equals the supermolecular full-BSE
  root gradient, with the orbital-rotation terms vanishing.
- the POLE GUARD decides from a Davidson starved of cycles when its Ritz
  value and residual allow it, and says it cannot otherwise: one cycle cannot
  decide, five pass with a warning and leave A_eff unchanged, and an Omega_0
  at the lowest eigenvalue on Q is refused however short the Davidson. With
  the guard bypassed, the resolvent's conjugate gradients refuse an Omega_0
  above that eigenvalue on their own (non-positive curvature).
- the elements in point charges, both charge-transfer diabats explicit,
  against finite differences, and the iterative gradient against the dense
  one.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import dataclasses

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerics import constants
from src.environments.environment import PointCharges
from src.fragments.localization import FragmentOrbitals
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.fragments import partition as fragment_partition
from src.gradients.fragment_diabatic import DiabaticGradient, DiabaticSurface
from src.gradients.gwbse.fragment_diabatic import BSEFragmentMethod
from src.Base.geometry.geometry import displaced
from tests.feshbach_oracle import FeshbachOracle
from tests.fragment_diabatic_fd import (derivative_ladder, diabatic_derivative,
                                     linear_vibronic_coupling)
from tests.isdf_test_grid import g1
from src.gradients.gwbse.bse_isdf import bse_solve
from src.gradients.gwbse.fragment_bse import BSEOperator
from src.fragments.checkpoint import PartitionCheckpoint
from src.fragments.partition import FragmentPartition, to_local
from src.Base.numerics.numerics import numerics_of

ETHYLENE = [('C', (0, 0, 0.667)), ('C', (0, 0, -0.667)),
            ('H', (0, 0.923, 1.238)), ('H', (0, -0.923, 1.238)),
            ('H', (0, 0.923, -1.238)), ('H', (0, -0.923, -1.238))]
DIMER = ETHYLENE + [(s, (x + 4.0, y + 0.3, z + 0.2)) for s, (x, y, z) in ETHYLENE]
FRAGMENTS = [range(6), range(6, 12)]
SITES = {0: 1, 1: 1}
BOTH_CT = {(0, 1): 1, (1, 0): 1}
#: Charges (Angstrom) that pull one charge-transfer diabat down; Omega_0 is set
#: below every diabat, because in this field a site moves up past the mean.
CHARGES = ([[-5.0, 0, 0], [9.0, 0, 0], [2.0, 6.0, 0]], [0.3, -0.3, 0.2])
OMEGA0_CHARGED = 0.31
#: Omega_0 for the neutral dimer. The pole guard asks it below the lowest
#: eigenvalue on Q by FRAGMENT_POLE_MARGIN (0.01 Ha). With one state per site
#: that eigenvalue is 0.3161 Ha (Tamm-Dancoff) and 0.3133 Ha (full BSE), so
#: Omega_0 must stay under 0.3061 and 0.3033 Ha; the default, the mean of the
#: two site states (0.3207 Ha), is refused. The lowest site state is 0.3189 Ha.
OMEGA0 = 0.30
#: The pole guard's test (full BSE, iterative): far enough below Q's lowest
#: eigenvalue (0.3133 Ha) that five Davidson cycles decide it with a warning,
#: while one cycle cannot (Ritz value 0.029 Ha, |r| 0.16 at 0.28 Ha; at 0.30 Ha
#: five cycles stopped 0.003 Ha short of the pole and could not decide).
OMEGA0_GUARD = 0.28
BASIS, AUX = 'cc-pvdz', 'cc-pvdz-ri'
#: The quasiparticle set every chain here solves: HOMO-1..LUMO+1 of the dimer
#: (16 occupied). The set is not what this file tests, and the admitted set
#: makes every displaced chain's GW solve several times dearer (27 orbitals
#: against 4; the file took more than twice as long); the energies quoted
#: above are on this set.
PINNED_SET = (14, 15, 16, 17)


def factory(mol):
    mf = scf.RHF(mol).density_fit(AUX)
    mf.conv_tol, mf.conv_tol_grad, mf.verbose = 1e-13, 1e-11, 0
    mf.max_cycle = 300
    return mf.run()


@pytest.fixture(scope='module')
def chain():
    mol = gto.M(atom=DIMER, basis=BASIS, verbose=0)
    return ExcitedStateChain(mol, factory, bse_tda=True, numerics=numerics_of({'auxbasis': AUX, 'counts': g1(mol), 'qp_window': PINNED_SET}))


@pytest.fixture(scope='module')
def charged_chain():
    mol = gto.M(atom=DIMER, basis=BASIS, verbose=0)
    return ExcitedStateChain(mol, factory, bse_tda=True, environment=PointCharges(*CHARGES), numerics=numerics_of({'auxbasis': AUX, 'counts': g1(mol), 'qp_window': PINNED_SET}))


@pytest.fixture(scope='module')
def full_chain():
    mol = gto.M(atom=DIMER, basis=BASIS, verbose=0)
    return ExcitedStateChain(mol, factory, bse_tda=False, numerics=numerics_of({'auxbasis': AUX, 'counts': g1(mol), 'qp_window': PINNED_SET}))


@pytest.fixture(scope='module')
def charged_full_chain():
    mol = gto.M(atom=DIMER, basis=BASIS, verbose=0)
    return ExcitedStateChain(mol, factory, bse_tda=False, environment=PointCharges(*CHARGES), numerics=numerics_of({'auxbasis': AUX, 'counts': g1(mol), 'qp_window': PINNED_SET}))


@pytest.fixture(scope='module')
def gradient(chain):
    return DiabaticGradient(BSEFragmentMethod(chain), FRAGMENTS, SITES, omega0=OMEGA0)


def force_iterative(monkeypatch):
    """Every block, guard, resolvent and response iterative: both dense
    limits (`partition.dense_limit`) below the smallest block here."""
    monkeypatch.setattr(fragment_partition, 'FRAGMENT_DENSE_MAX', 10)
    monkeypatch.setattr(fragment_partition, 'FRAGMENT_MATRIX_FREE_DENSE_MAX', 10)


def random_direction(natm, seed):
    d = np.random.default_rng(seed).normal(size=(natm, 3))
    return d / np.linalg.norm(d)


@pytest.fixture(scope='module')
def operator(chain):
    return BSEOperator.from_chain(chain, route='dense')[0]


@pytest.fixture(scope='module')
def orbitals(chain):
    return FragmentOrbitals.from_mf(chain.mf0, FRAGMENTS)


@pytest.fixture(scope='module')
def partition(operator, orbitals):
    return FragmentPartition.build(operator, orbitals, SITES, omega0=OMEGA0)


def test_localization_is_orthonormal_stationary_and_assigned(chain, orbitals):
    s = chain.mol0.intor_symmetric('int1e_ovlp')
    for c in (orbitals.c_occ, orbitals.c_vir):
        assert np.abs(c.T @ s @ c - np.eye(c.shape[1])).max() < 1e-12
    # between fragments; inside one the functional is nearly flat and unused
    assert max(g[0] for g in orbitals.pm_gradient.values()) < 1e-8
    assert min(orbitals.occ_weights.min(), orbitals.vir_weights.min()) \
        >= constants.LOCALIZED_ASSIGNMENT_FLOOR
    n_occ, n_vir = orbitals.counts()
    assert list(n_occ) == [8, 8]


def test_diabats_depend_on_the_fragment_subspaces_only(operator, orbitals,
                                                       partition):
    rng = np.random.default_rng(3)

    def rotate(u, labels):
        u = u.copy()
        for f in np.unique(labels):
            idx = np.flatnonzero(labels == f)
            q = np.linalg.qr(rng.normal(size=(idx.size, idx.size)))[0]
            u[:, idx] = u[:, idx] @ q
        return u
    turned = dataclasses.replace(
        orbitals, u_occ=rotate(orbitals.u_occ, orbitals.occ_labels),
        u_vir=rotate(orbitals.u_vir, orbitals.vir_labels))
    # a local orbital's sign is what symmetry leaves to the last bits
    # (ethylene's pi*): fragment 0's virtuals flipped
    flipped = dataclasses.replace(
        orbitals, u_vir=orbitals.u_vir * np.where(orbitals.vir_labels == 0,
                                                  -1.0, 1.0))
    for case, orbs in (('rotated', turned), ('flipped', flipped)):
        other = FragmentPartition.build(operator, orbs, SITES,
                                        omega0=partition.omega0)
        # signed: the diabats' phase is their transition density's
        # (`partition.diabat_phase`), which no local orbital's sign moves
        for name, a, b in (('a_eff', other.a_eff, partition.a_eff),
                           ('sigma', other.sigma, partition.sigma),
                           ('dsigma', other.dsigma, partition.dsigma),
                           ('p', other.p_canonical(),
                            partition.p_canonical())):
            assert np.abs(a - b).max() < 1e-10, (case, name)


def test_partition_is_the_exact_feshbach_elimination(operator, orbitals,
                                                     partition):
    t = orbitals.transition_rotation()
    a_loc = t.T @ operator.dense @ t
    oracle = FeshbachOracle(a_loc, partition.p_local)
    assert np.abs(oracle.sigma(partition.omega0) - partition.sigma).max() < 1e-12
    assert np.abs(oracle.dsigma(partition.omega0)
                  - partition.dsigma).max() < 1e-12
    w, x = np.linalg.eigh(operator.dense)
    for guess in np.linalg.eigvalsh(partition.a_eff):
        om, _, z = oracle.root(guess)
        k = int(np.argmin(np.abs(w - om)))
        assert abs(om - w[k]) < 1e-10
        p_weight = np.sum((partition.p_local.T
                           @ orbitals.to_local(x[:, [k]])[:, 0]) ** 2)
        assert abs(z - p_weight) < 1e-10


def test_isdf_action_and_iterative_path_match_dense(chain, operator, orbitals,
                                                    partition, monkeypatch):
    isdf = BSEOperator.from_chain(chain, route='isdf')[0]
    x = np.random.default_rng(5).normal(size=(operator.n_ov, 3))
    assert np.abs(isdf.apply(x) - operator.dense @ x).max() < 1e-10
    force_iterative(monkeypatch)
    iterative = FragmentPartition.build(isdf, orbitals, SITES,
                                        omega0=partition.omega0)
    assert np.abs(np.diag(iterative.a_eff)
                  - np.diag(partition.a_eff)).max() < 1e-8
    assert np.abs(np.abs(iterative.a_eff)
                  - np.abs(partition.a_eff)).max() < 1e-8


def test_root_gradient_is_the_supermolecular_root_gradient(chain, operator):
    ref, info = chain.excitation_gradient()
    omega = np.linalg.eigvalsh(operator.dense)[0]
    assert abs(info['omega'] - omega) < 1e-10
    # two states per site: the lowest root (0.3136 Ha) lies within the pole
    # margin of Q's lowest eigenvalue with one (0.3161 Ha), and Omega_0 must
    # equal the root here; with two Q starts at 0.3369 Ha
    grad = DiabaticGradient(BSEFragmentMethod(chain), FRAGMENTS, TWO_PER_SITE, omega0=omega)
    g, d = grad.root_gradient(omega)
    assert np.abs(g - ref).max() < 1e-8 * max(1.0, np.abs(ref).max())
    assert np.abs(d['canonical']).max() < 1e-10
    assert np.abs(d['localization']).max() < 1e-10


def test_element_gradients_match_finite_differences(chain, gradient):
    direction = random_direction(chain.mol0.natm, 7)
    ladder = derivative_ladder(BSEFragmentMethod(chain), FRAGMENTS, SITES, direction,
                               omega0=gradient.partition.omega0,
                               steps=(1e-3, 5e-4))
    fd = ladder['richardson'][-1]
    scale = np.abs(fd).max()
    for a, b in ((0, 0), (1, 1), (0, 1)):
        g, d = gradient.element(a, b)
        an = float((g * direction).sum())
        assert abs(an - fd[a, b]) < 2e-5 * scale, (a, b)
        assert np.abs(d['localization']).max() > 0.0


@pytest.mark.parametrize('dressed', [True, False])
def test_elements_in_point_charges_match_finite_differences(charged_chain,
                                                            dressed):
    direction = random_direction(charged_chain.mol0.natm, 11)
    grad = DiabaticGradient(BSEFragmentMethod(charged_chain), FRAGMENTS, SITES, BOTH_CT,
                            omega0=OMEGA0_CHARGED, dressed=dressed)
    key = 'a_eff' if dressed else 'a_pp'
    fd = [diabatic_derivative(BSEFragmentMethod(charged_chain), FRAGMENTS, SITES, direction,
                              BOTH_CT, omega0=OMEGA0_CHARGED, step=h)[0][key]
          for h in (5e-4, 2.5e-4)]
    fd = (4.0 * fd[1] - fd[0]) / 3.0
    scale = np.abs(fd).max()
    n = len(grad.partition.labels)
    for a in range(n):
        for b in range(a, n):
            an = float((grad.element(a, b)[0] * direction).sum())
            assert abs(an - fd[a, b]) < 1e-6 * scale, (a, b)


def test_charge_transfer_diabat_surface_gradient(charged_chain):
    direction = random_direction(charged_chain.mol0.natm, 13)
    surf = DiabaticSurface(BSEFragmentMethod(charged_chain), FRAGMENTS, SITES, 'ct 0->1.0',
                           BOTH_CT, omega0=OMEGA0_CHARGED)
    g, e, _ = surf.total_gradient()
    mol0 = charged_chain.mol0

    def central(h):
        return (surf.total_energy(displaced(mol0, h * direction))
                - surf.total_energy(displaced(mol0, -h * direction))) / (2 * h)
    # Richardson over (1e-3, 5e-4): a single central difference leaves an h^2
    # error of a few 1e-5 relative on a direction where the slope is small
    fd = (4.0 * central(5e-4) - central(1e-3)) / 3.0
    an = float((g * direction).sum())
    assert abs(an - fd) < 1e-6 * np.abs(g).max()
    assert abs(e - surf.total_energy()) < 1e-10


def test_linear_vibronic_coupling_is_the_projected_gradients(chain, gradient):
    natm = chain.mol0.natm
    rng = np.random.default_rng(17)
    modes = np.linalg.qr(rng.normal(size=(3 * natm, 4)))[0]
    masses = np.ones(natm)
    lvc = linear_vibronic_coupling(gradient, modes, masses)
    assert np.allclose(lvc['energies'], gradient.partition.a_eff)
    assert np.abs(lvc['kappa'] - lvc['kappa'].transpose(1, 0, 2)).max() == 0.0
    g01 = gradient.element(0, 1)[0]
    assert np.abs(lvc['kappa'][0, 1] - modes.T @ g01.ravel()).max() < 1e-12


def test_iterative_gradient_matches_dense(chain, gradient, monkeypatch):
    dense = {ab: gradient.element(*ab)[0] for ab in ((0, 0), (0, 1))}
    force_iterative(monkeypatch)
    iterative = DiabaticGradient(BSEFragmentMethod(chain), FRAGMENTS, SITES, route='isdf',
                                 omega0=gradient.partition.omega0)
    for ab, ref in dense.items():
        g = iterative.element(*ab)[0]
        assert min(np.abs(g - ref).max(), np.abs(g + ref).max()) \
            < 1e-7 * np.abs(ref).max()


#: Two states in each site block; Omega_0 near the lowest site states. Q's
#: lowest eigenvalue is 0.3369 Ha (both kernels), so Omega_0 may go up to
#: 0.3269 Ha; the two site states of a block lie at 0.3189 and 0.3346 Ha.
TWO_PER_SITE = {0: 2, 1: 2}
OMEGA0_TWO = 0.30


def check_elements(chain, sites, ct, omega0, seed, tol, steps=(1e-3, 5e-4)):
    direction = random_direction(chain.mol0.natm, seed)
    grad = DiabaticGradient(BSEFragmentMethod(chain), FRAGMENTS, sites, ct, omega0=omega0)
    fd = [diabatic_derivative(BSEFragmentMethod(chain), FRAGMENTS, sites, direction, ct,
                              omega0=omega0, step=h)[0]['a_eff']
          for h in steps]
    fd = (4.0 * fd[1] - fd[0]) / 3.0
    scale = np.abs(fd).max()
    n = len(grad.partition.labels)
    for a in range(n):
        for b in range(a, n):
            an = float((grad.element(a, b)[0] * direction).sum())
            assert abs(an - fd[a, b]) < tol * scale, (a, b)


@pytest.mark.parametrize('tda', [True, False])
def test_two_states_in_one_block_match_finite_differences(chain, full_chain,
                                                          tda):
    check_elements(chain if tda else full_chain, TWO_PER_SITE, None,
                   OMEGA0_TWO, 7, 2e-5)


@pytest.fixture(scope='module')
def full_operator(full_chain):
    return BSEOperator.from_chain(full_chain, route='dense')[0]


@pytest.fixture(scope='module')
def full_partition(full_operator, orbitals):
    return FragmentPartition.build(full_operator, orbitals, SITES,
                                   omega0=OMEGA0)


def test_full_bse_partition_is_the_exact_feshbach_elimination(
        full_operator, orbitals, full_partition):
    op, part = full_operator, full_partition
    n = op.n_ov
    t = orbitals.transition_rotation()
    zero = np.zeros_like(t)
    tt = np.block([[t, zero], [zero, t]])
    oracle = FeshbachOracle(tt.T @ op.dense @ tt, part.p_local, op.metric)
    assert np.abs(oracle.sigma(part.omega0) - part.sigma).max() < 1e-12
    assert np.abs(oracle.dsigma(part.omega0) - part.dsigma).max() < 1e-12
    w, x, y = bse_solve(op.dense[:n, :n], op.dense[:n, n:])
    for guess in np.linalg.eigvalsh(part.a_eff):
        om, _, z = oracle.root(guess)
        k = int(np.argmin(np.abs(w - om)))
        assert abs(om - w[k]) < 1e-10
        v = to_local(orbitals, np.vstack([x[:, [k]], y[:, [k]]]))[:, 0]
        assert abs(z - np.sum((part.p_local.T @ (op.metric * v)) ** 2)) < 1e-10


def test_full_bse_isdf_action_and_iterative_path_match_dense(
        full_chain, full_operator, orbitals, full_partition, monkeypatch):
    isdf = BSEOperator.from_chain(full_chain, route='isdf')[0]
    x = np.random.default_rng(5).normal(size=(full_operator.dim, 3))
    assert np.abs(isdf.apply(x) - full_operator.dense @ x).max() < 1e-10
    force_iterative(monkeypatch)
    iterative = FragmentPartition.build(isdf, orbitals, SITES,
                                        omega0=full_partition.omega0)
    assert np.abs(np.diag(iterative.a_eff)
                  - np.diag(full_partition.a_eff)).max() < 1e-8
    assert np.abs(np.abs(iterative.a_eff)
                  - np.abs(full_partition.a_eff)).max() < 1e-8
    assert abs(iterative.q_lowest - full_partition.q_lowest) < 1e-6


def test_full_bse_root_gradient_is_the_supermolecular_root_gradient(
        full_chain, full_operator):
    ref, info = full_chain.excitation_gradient()
    n = full_operator.n_ov
    omega = bse_solve(full_operator.dense[:n, :n],
                      full_operator.dense[:n, n:])[0][0]
    assert abs(info['omega'] - omega) < 1e-10
    # two states per site, as in the Tamm-Dancoff gate: the lowest root lies
    # within the pole margin of Q's lowest eigenvalue with one (0.3133 Ha)
    grad = DiabaticGradient(BSEFragmentMethod(full_chain), FRAGMENTS, TWO_PER_SITE, omega0=omega)
    g, d = grad.root_gradient(omega)
    assert np.abs(g - ref).max() < 1e-8 * max(1.0, np.abs(ref).max())
    assert np.abs(d['canonical']).max() < 1e-10
    assert np.abs(d['localization']).max() < 1e-10


def test_full_bse_elements_in_point_charges_match_finite_differences(
        charged_full_chain):
    check_elements(charged_full_chain, SITES, BOTH_CT, OMEGA0_CHARGED, 11,
                   1e-6, steps=(5e-4, 2.5e-4))


def test_full_bse_iterative_gradient_matches_dense(full_chain, monkeypatch):
    dense = DiabaticGradient(BSEFragmentMethod(full_chain), FRAGMENTS, SITES, omega0=OMEGA0)
    ref = {ab: dense.element(*ab)[0] for ab in ((0, 0), (0, 1))}
    force_iterative(monkeypatch)
    iterative = DiabaticGradient(BSEFragmentMethod(full_chain), FRAGMENTS, SITES, route='isdf',
                                 omega0=dense.partition.omega0)
    for ab, r in ref.items():
        g = iterative.element(*ab)[0]
        assert min(np.abs(g - r).max(), np.abs(g + r).max()) \
            < 1e-7 * np.abs(r).max()


def test_an_unconverged_pole_guard_decides_or_says_it_cannot(
        full_chain, orbitals, full_partition, monkeypatch):
    isdf = BSEOperator.from_chain(full_chain, route='isdf')[0]
    force_iterative(monkeypatch)
    converged = FragmentPartition.build(isdf, orbitals, SITES, omega0=OMEGA0_GUARD)
    monkeypatch.setattr(fragment_partition, 'FRAGMENT_GUARD_MAX_CYCLE', 1)
    with pytest.raises(RuntimeError, match='cannot decide'):
        FragmentPartition.build(isdf, orbitals, SITES, omega0=OMEGA0_GUARD)
    monkeypatch.setattr(fragment_partition, 'FRAGMENT_GUARD_MAX_CYCLE', 5)
    with pytest.warns(RuntimeWarning, match='pole guard'):
        short = FragmentPartition.build(isdf, orbitals, SITES, omega0=OMEGA0_GUARD)
    # the guard decides; Sigma never depended on it
    assert np.abs(short.a_eff - converged.a_eff).max() < 1e-12
    # The value it reports is one Newton step from the lowest Ritz pair (mu, x)
    # of H(om) = K - om S on Q + (a term >= 0 on P): om + mu / x^T S x, with x
    # on Q. That is the quotient x^T K x / x^T S x plus a term >= 0. K is
    # symmetric and positive definite, so for x^T S x > 0 (the step is taken
    # only then) the quotient is never below the lowest positive eigenvalue of
    # the pencil, however short the Davidson. Above it the guard promises no
    # more than the residual it reports, which its verdict subtracts. The
    # iterative and the dense value of that eigenvalue agree to 1e-6.
    above = short.q_lowest - full_partition.q_lowest
    assert -1e-6 < above < short.guard_flags['q_lowest_unconverged']['residual']
    monkeypatch.setattr(fragment_partition, 'FRAGMENT_GUARD_MAX_CYCLE', 2)
    with pytest.raises(ValueError, match='not below the lowest positive'):
        FragmentPartition.build(isdf, orbitals, SITES,
                                omega0=full_partition.q_lowest)


def test_the_resolvent_refuses_an_indefinite_q_block(
        full_chain, orbitals, full_partition, monkeypatch):
    isdf = BSEOperator.from_chain(full_chain, route='isdf')[0]
    force_iterative(monkeypatch)
    # a guard that always passes: the conjugate gradients are on their own
    monkeypatch.setattr(FragmentPartition, '_q_lowest',
                        staticmethod(lambda *a, **k: 10.0))
    with pytest.raises(ValueError, match='non-positive curvature'):
        FragmentPartition.build(isdf, orbitals, SITES,
                                omega0=full_partition.q_lowest + 0.02)


def counting(monkeypatch):
    """Count the solves of each long stage of `FragmentPartition.build`."""
    calls = dict(blocks=0, guard=0, resolvent=0)
    for name, key in (('_lowest', 'blocks'), ('_guard_lowest', 'guard'),
                      ('_batched_cg', 'resolvent')):
        def wrap(*a, _f=getattr(fragment_partition, name), _k=key, **kw):
            calls[_k] += 1
            return _f(*a, **kw)
        monkeypatch.setattr(fragment_partition, name, wrap)
    return calls


def same_partition(a, b):
    for name in ('p_local', 'y_local', 'a_pp', 'sigma', 'dsigma', 'gaps'):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name
    assert a.q_lowest == b.q_lowest and a.omega0 == b.omega0
    assert a.labels == b.labels


@pytest.mark.parametrize('iterative', [False, True])
def test_a_restored_partition_is_the_fresh_one_and_skips_the_solves(
        chain, operator, orbitals, tmp_path, monkeypatch, iterative):
    if iterative:
        force_iterative(monkeypatch)
    calls = counting(monkeypatch)
    fresh = FragmentPartition.build(operator, orbitals, SITES, BOTH_CT,
                                   omega0=OMEGA0)
    first = FragmentPartition.build(
        operator, orbitals, SITES, BOTH_CT, omega0=OMEGA0, checkpoint=PartitionCheckpoint(
            tmp_path, tag='t'))
    same_partition(fresh, first)
    solved = dict(calls)
    if iterative:
        assert all(n > 0 for n in solved.values())
    again = FragmentPartition.build(
        operator, orbitals, SITES, BOTH_CT, omega0=OMEGA0, checkpoint=PartitionCheckpoint(
            tmp_path, tag='t'))
    assert calls == solved, 'a restore ran a solve'
    same_partition(first, again)
    # the element gradients of the restored partition are the fresh one's
    fresh_g = DiabaticGradient(BSEFragmentMethod(chain), FRAGMENTS, SITES, BOTH_CT, omega0=OMEGA0)
    solved = dict(calls)
    restored = DiabaticGradient(BSEFragmentMethod(chain), FRAGMENTS, SITES, BOTH_CT,
                                omega0=OMEGA0, checkpoint=PartitionCheckpoint(tmp_path,
                                                               tag='t'))
    assert calls == solved
    # the partition is bit-identical, but each DiabaticGradient localizes on
    # its own, and with several threads two localizations differ by a
    # rotation inside each fragment that the element gradient follows: a
    # fresh gradient at 1 thread against one at 2 threads differs by 1.0e-7
    # relative on (0, 0), (0, 1) and (1, 2), while a gradient restored at 2
    # threads from a checkpoint written at 1 thread equals the fresh one at
    # 2 threads bitwise. The iterative case adds the response solve's own
    # run-to-run noise (MINRES to its tolerance).
    bar = 1e-7 if iterative else 1e-6
    for ab in ((0, 0), (0, 1), (1, 2)):
        g, h = fresh_g.element(*ab)[0], restored.element(*ab)[0]
        assert np.abs(g - h).max() < bar * np.abs(g).max()


def test_a_changed_key_refuses_the_checkpoint(chain, operator, orbitals,
                                              tmp_path, monkeypatch):
    force_iterative(monkeypatch)
    calls = counting(monkeypatch)

    def build(op=operator, orbs=orbitals, sites=SITES, tag='t',
              omega0=OMEGA0, **kw):
        return FragmentPartition.build(
            op, orbs, sites, BOTH_CT, omega0=omega0, checkpoint=PartitionCheckpoint(
                tmp_path, tag=tag), **kw)

    def count(**kw):
        before = dict(calls)
        build(**kw)
        return {k: calls[k] - before[k] for k in calls}
    base = build()
    assert count() == dict(blocks=0, guard=0, resolvent=0)
    # Omega_0 moves the guard and the resolvent, not the blocks
    moved = count(omega0=base.omega0 - 0.001)
    assert moved['blocks'] == 0 and moved['guard'] > 0 \
        and moved['resolvent'] > 0
    # a displaced geometry, the same orbital identity: everything is solved
    mol = displaced(chain.mol0, 1e-3 * random_direction(chain.mol0.natm, 3))
    mol, mf = chain.mean_field(mol)
    op = BSEOperator.from_chain(chain, mol, mf, route='dense')[0]
    orbs = FragmentOrbitals.from_mf(mf, FRAGMENTS, reference=orbitals)
    assert all(n > 0 for n in count(op=op, orbs=orbs,
                                    omega0=base.omega0).values())
    # other diabats, another tag (code commit), another tolerance
    assert count(sites=TWO_PER_SITE, omega0=OMEGA0_TWO)['blocks'] > 0
    assert all(n > 0 for n in count(tag='other').values())
    assert all(n > 0 for n in count(tol=1e-9).values())
    # the last write was the tolerance's: the original is refused again
    assert count()['blocks'] > 0


def test_a_torn_checkpoint_file_is_a_miss(operator, orbitals, tmp_path):
    ckpt = PartitionCheckpoint(tmp_path, tag='t')
    FragmentPartition.build(operator, orbitals, SITES, omega0=OMEGA0,
                            checkpoint=ckpt)
    (tmp_path / 'guard.npz').write_bytes(b'not an npz')
    again = FragmentPartition.build(operator, orbitals, SITES, omega0=OMEGA0,
                                    checkpoint=PartitionCheckpoint(
                                        tmp_path, tag='t'))
    same_partition(again, FragmentPartition.build(operator, orbitals, SITES,
                                                  omega0=OMEGA0))


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
