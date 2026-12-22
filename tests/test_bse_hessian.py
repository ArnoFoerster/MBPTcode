"""The analytic BSE@G0W0 Hessian on the dense quasi-boson route
(`DenseBSESurface.hessian`, `hessian_vectors`; target tangent
`quasi_boson_tangent.OmegaTangent`).

Three layers, each against its own reference:
  * the plasmon-frame partials of Omega against the force's own
    (`BSEqbAdjoint.partials` with its amplitude multiplier);
  * their tangent against a Richardson central difference in MO-integral
    space, with the frozen conventions held: no SCF, no geometry;
  * the Hessian against a Richardson central difference of the analytic
    force, with the identities a nuclear Hessian obeys.
On Hartree-Fock and on Kohn-Sham references (global hybrids, where each root
also carries the static shift <p|Sigma_x - v_xc|p>), with exact and fitted
integrals; in the diagonal mode and with the quasiparticle Hamiltonian of
'A_sw' and 'full' (`quasi_boson_hamiltonian_tangent`), whose Kohn-Sham pairs
are taken inside their gap switch and, at one geometry, with the pole gate on
its ramp. And the refusals, each with its reason.
"""
import tracemalloc
import types

import numpy as np
import pytest
from pyscf import gto

from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse.dense_surfaces import DenseBSESurface, tight_rhf
from src.gradients.gwbse.quasi_boson_adjoint import BSEqbAdjoint
from src.gradients.gwbse.quasi_boson_hamiltonian import QBHamiltonian
from src.gradients.gwbse.quasi_boson_hamiltonian_tangent import (
    OmegaHamiltonianTangent)
from src.gradients.gwbse.quasi_boson_tangent import OmegaTangent
from src.gradients.gwbse.targets import add_z_contribution, solve_Z
from src.gradients.orbital_tangents import MOTangents
from src.SingleReference.common.eri_blocks import mo_eri
from tests.test_dense_surfaces import solvated_pair
from tests.test_drpa_hessian import AUX, df_rhf, kohn_sham

STEP = 2e-3          # Bohr; Richardson over STEP and STEP / 2
MO_STEP = 2e-4       # along a unit-scale direction in (eps, ERI)
Z_TOL = 1e-14        # the force's amplitude multiplier, solved to rounding

WATER = 'O 0 0 0.12; H 0 1.43 -0.95; H 0.1 -1.40 -0.97'
#: Wide Kohn-Sham pair switch (Ha): several pairs of WATER inside their gap
#: switch, 0 < b < 1.
WIDE = (0.02, 0.12)
#: Water (cc-pVDZ, Hartree-Fock, BSEtda@GW, A_sw, WIDE) with both O-H bonds
#: of tests.molecules.WATER_C1 stretched by 1.071: pair (9, 11) has its pole
#: gate on the ramp, g = 0.50, an eigenvalue of 1 - Sigma' at 4.5.
WATER_GATE = ('O 0.000000000000 0.094486306228 0.221097956574; '
              'H 0.202389667941 1.525381258571 -0.962881600880; '
              'H 0.000000000000 -1.538798314055 -0.962881600880')


def molecule(atom, basis):
    """The molecule with its two-electron integrals held in memory whatever
    the process holds: pyscf's RHF keeps them only while the process's
    current memory and the integrals stay under max_memory, and otherwise
    builds J and K directly with screening, which moves the energy by ~4e-13
    and the forces by ~1e-11, past what a finite difference over 2.5e-4 Bohr
    can carry (the gate-ramp tangent case leaves the process at ~7 GB)."""
    mol = gto.M(atom=atom, unit='Bohr', basis=basis, verbose=0)
    mol.incore_anyway = True
    return mol


def water(basis='sto-3g'):
    return molecule(WATER, basis)


def sym8(G):
    """The 8-fold symmetric part of a four-index partial: what it contracts
    with a real (pq|rs)."""
    return (G + G.transpose(1, 0, 2, 3) + G.transpose(0, 1, 3, 2)
            + G.transpose(1, 0, 3, 2) + G.transpose(2, 3, 0, 1)
            + G.transpose(3, 2, 0, 1) + G.transpose(2, 3, 1, 0)
            + G.transpose(3, 2, 1, 0)) / 8.0


def solved(variant, spin, basis='6-31g', scf=None):
    mol = water(basis)
    surface = DenseBSESurface(mol, variant=variant, spin=spin,
                              numerics=Numerics(), scf=scf)
    mf = surface.scf_factory(mol)
    b, eri, nocc, norb, _ = surface._solve(mol, mf)
    return surface, mf, b, eri, nocc, norb


VARIANTS = [('BSE@GW', 'singlet'), ('BSEtda@GW', 'singlet'),
            ('BSE@GW', 'triplet'), ('BSE@GWtda', 'singlet'),
            ('BSEtda@GWtda', 'triplet')]


@pytest.mark.parametrize('variant,spin', VARIANTS)
def test_the_frame_partials_are_the_forces(variant, spin):
    """The plasmon-frame gradient is the force's, whose amplitude
    dependence goes through its own multiplier instead."""
    _, _, b, eri, nocc, norb = solved(variant, spin)
    gF, G4 = OmegaTangent(b, 0, eri).partials()
    gF0, G40, tg = b.partials(0)
    if tg is not None:
        add_z_contribution(b.qp.qb, solve_Z(b.qp.qb, tg, tol=Z_TOL), nocc,
                           norb, gF0, G40)
    assert np.abs((gF + gF.T) - (gF0 + gF0.T)).max() / 2 < 1e-12
    assert np.abs(sym8(G4) - sym8(G40)).max() < 1e-11


@pytest.mark.parametrize('variant,spin', VARIANTS)
def test_the_tangent_is_the_derivative_of_the_partials(variant, spin):
    """Against a Richardson central difference in (eps, ERI) at the frozen
    conventions (set, seeds, labels), the partials recomputed whole."""
    surface, mf, b, eri, nocc, norb = solved(variant, spin)
    rng = np.random.default_rng(7)
    deps = 0.05 * rng.normal(size=norb)
    deri = sym8(0.01 * rng.normal(size=(norb,) * 4))
    dgF, dG4 = OmegaTangent(b, 0, eri).tangent(np.diag(deps), deri)

    def partials_at(h):
        held = types.SimpleNamespace(mo_energy=mf.mo_energy + h * deps)
        at = BSEqbAdjoint(held, eri + h * deri, nocc,
                          screening=surface.screening,
                          bse_tda=surface.bse_tda, qp_orbs=surface.qp_set,
                          pinned=True, seeds=surface.seeds,
                          seed_labels=surface.seed_labels,
                          frozen=surface.qp_frozen, spin=spin)
        return OmegaTangent(at, 0, eri + h * deri).partials()

    diff = {}
    for h in (MO_STEP, MO_STEP / 2):
        p, m = partials_at(h), partials_at(-h)
        diff[h] = [(p[k] - m[k]) / (2 * h) for k in range(2)]
    rich = [(4 * diff[MO_STEP / 2][k] - diff[MO_STEP][k]) / 3
            for k in range(2)]
    eF = np.abs((dgF + dgF.T) - (rich[0] + rich[0].T)).max() / 2
    e4 = np.abs(sym8(dG4) - sym8(rich[1])).max()
    assert eF < 1e-7 * np.abs(rich[0]).max(), eF
    assert e4 < 1e-7 * np.abs(sym8(rich[1])).max(), e4


KS_VARIANTS = [('BSE@GW', 'singlet'), ('BSEtda@GW', 'triplet')]


@pytest.mark.parametrize('variant,spin', KS_VARIANTS)
def test_the_kohn_sham_shift_weights_are_the_forces(variant, spin):
    """On PBE0 the frame partials and the static shift's weights
    dOmega/d delta_p are the force's (`partials_with_shift`)."""
    _, _, b, eri, nocc, norb = solved(variant, spin, scf=kohn_sham('pbe0'))
    assert np.abs(b.qp.delta).max() > 0.1
    gF, G4, w = OmegaTangent(b, 0, eri).partials_with_shift()
    gF0, G40, tg, w0 = b.partials_with_shift(0)
    if tg is not None:
        add_z_contribution(b.qp.qb, solve_Z(b.qp.qb, tg, tol=Z_TOL), nocc,
                           norb, gF0, G40)
    assert np.abs((gF + gF.T) - (gF0 + gF0.T)).max() / 2 < 1e-12
    assert np.abs(sym8(G4) - sym8(G40)).max() < 1e-11
    assert np.abs(w - np.asarray(w0)).max() < 1e-12


@pytest.mark.parametrize('variant,spin', KS_VARIANTS)
def test_the_shift_tangent_is_the_derivative_of_the_partials(variant, spin):
    """The tangent along (eps, ERI, delta) against a Richardson central
    difference with the shifts moved too; the weights' tangent with it."""
    surface, mf, b, eri, nocc, norb = solved(variant, spin,
                                             scf=kohn_sham('pbe0'))
    rng = np.random.default_rng(11)
    deps = 0.05 * rng.normal(size=norb)
    ddelta = 0.05 * rng.normal(size=norb)
    deri = sym8(0.01 * rng.normal(size=(norb,) * 4))
    delta = np.asarray(b.qp.delta, float)
    dgF, dG4, dw = OmegaTangent(b, 0, eri).tangent_with_shift(
        np.diag(deps), deri, ddelta)

    def partials_at(h):
        held = types.SimpleNamespace(mo_energy=mf.mo_energy + h * deps)
        at = BSEqbAdjoint(held, eri + h * deri, nocc,
                          screening=surface.screening,
                          bse_tda=surface.bse_tda, qp_orbs=surface.qp_set,
                          pinned=True, seeds=surface.seeds,
                          seed_labels=surface.seed_labels,
                          frozen=surface.qp_frozen, spin=spin,
                          delta=delta + h * ddelta)
        return OmegaTangent(at, 0, eri + h * deri).partials_with_shift()

    diff = {}
    for h in (MO_STEP, MO_STEP / 2):
        p, m = partials_at(h), partials_at(-h)
        diff[h] = [(p[k] - m[k]) / (2 * h) for k in range(3)]
    rich = [(4 * diff[MO_STEP / 2][k] - diff[MO_STEP][k]) / 3
            for k in range(3)]
    eF = np.abs((dgF + dgF.T) - (rich[0] + rich[0].T)).max() / 2
    e4 = np.abs(sym8(dG4) - sym8(rich[1])).max()
    ew = np.abs(dw - rich[2]).max()
    assert eF < 1e-7 * np.abs(rich[0]).max(), eF
    assert e4 < 1e-7 * np.abs(sym8(rich[1])).max(), e4
    assert ew < 1e-7 * np.abs(rich[2]).max(), ew


COUPLED = [('A_sw', None, 'BSE@GW', 'singlet'),
           ('full', None, 'BSEtda@GW', 'singlet'),
           ('A_sw', 'pbe0', 'BSE@GW', 'singlet'),
           ('full', 'pbe0', 'BSE@GW', 'singlet'),
           ('A_sw', 'bhandhlyp', 'BSEtda@GW', 'triplet')]


def coupled(mode, functional, variant, spin, atom=WATER, basis='6-31g'):
    mol = molecule(atom, basis)
    surface = DenseBSESurface(
        mol, variant=variant, spin=spin, numerics=Numerics(),
        scf=None if functional is None else kohn_sham(functional),
        qp_mode=mode, qp_ks_block=WIDE, qp_orbs=range(mol.nao))
    mf = surface.scf_factory(mol)
    b, eri, nocc, norb, _ = surface._solve(mol, mf)
    return surface, mf, b, eri, nocc, norb


def as_matrix(w):
    w = np.asarray(w, float)
    return np.diag(w) if w.ndim == 1 else 0.5 * (w + w.T)


@pytest.mark.parametrize('mode,functional,variant,spin', COUPLED)
def test_the_hamiltonian_and_its_partials_are_the_forces(mode, functional,
                                                         variant, spin):
    """H rebuilt on jets is the solve's, with Kohn-Sham pairs inside their
    gap switch; the frame partials and the static block's weights are the
    force's."""
    _, _, b, eri, nocc, norb = coupled(mode, functional, variant, spin)
    assert any(0.0 < r['b'] < 1.0 for r in b.qp_coupling.ks_pairs)
    omega = OmegaHamiltonianTangent(b, 0, eri)
    gF, G4, w = omega.partials_with_shift()
    members = sorted(set(b.qp_roots) | set(b.qp_frozen))
    H = np.zeros((norb, norb))
    for (p, q), jet in omega.hj.h.items():
        H[p, q] = H[q, p] = jet.v
    sub = np.ix_(members, members)
    assert np.abs(H[sub] - b.qp_coupling.h[sub]).max() < 1e-14
    gF0, G40, tg, w0 = b.partials_with_shift(0)
    if tg is not None:
        add_z_contribution(b.qp.qb, solve_Z(b.qp.qb, tg, tol=Z_TOL), nocc,
                           norb, gF0, G40)
    assert np.abs((gF + gF.T) - (gF0 + gF0.T)).max() / 2 < 1e-12
    assert np.abs(sym8(G4) - sym8(G40)).max() < 1e-11
    if functional is not None:
        assert np.abs(as_matrix(w) - as_matrix(w0)).max() < 1e-12


TANGENT_CASES = {
    'A_sw-hf': (('A_sw', None, 'BSE@GW', 'singlet'), {}),
    'A_sw-pbe0': (('A_sw', 'pbe0', 'BSE@GW', 'singlet'), {}),
    'full-pbe0': (('full', 'pbe0', 'BSEtda@GW', 'singlet'), {}),
    'gate-ramp': (('A_sw', None, 'BSEtda@GW', 'singlet'),
                  {'atom': WATER_GATE, 'basis': 'cc-pvdz'}),
}


TANGENT_PEAK_BYTES = 1.5e9


@pytest.mark.parametrize('case', sorted(TANGENT_CASES))
def test_the_hamiltonian_tangent_is_the_derivative_of_the_partials(
        case, monkeypatch):
    """The tangent along (eps, ERI, Sigma_x - v_xc) against a Richardson
    central difference with H rebuilt at each point: the switches, the
    edge means, the pairs' Z^1/2 and normalizer and the pole gate twice.
    On 'gate-ramp' WIDE also reaches frozen orbitals near-degenerate in the
    mean field, whose blended shifts this route refuses
    (`qp_frozen_blend`); the case then holds the reference's shifts."""
    args, kw = TANGENT_CASES[case]
    if case == 'gate-ramp':
        b = coupled(*args, **kw)[2]
        assert b.qp_frozen_blend is not None
        with pytest.raises(NotImplementedError, match='blended shifts'):
            OmegaHamiltonianTangent(b, 0, np.zeros((1, 1, 1, 1)))
        monkeypatch.setattr(DenseBSESurface, '_frozen_blend',
                            lambda self, mf, nocc: None)
    surface, mf, b, eri, nocc, norb = coupled(*args, **kw)
    ham = b.qp_coupling
    if case == 'gate-ramp':
        assert any(0.0 < r['pole_gate'] < 1.0 for r in ham.ks_pairs)
    rng = np.random.default_rng(5)
    deps = 0.05 * rng.normal(size=norb)
    deri = sym8(0.01 * rng.normal(size=(norb,) * 4))
    dO = np.zeros((norb, norb))
    if ham.static is not None:
        dO = 0.02 * rng.normal(size=(norb, norb))
        dO = 0.5 * (dO + dO.T)
    delta = np.asarray(b.qp.delta, float)
    tracemalloc.start()
    try:
        dgF, dG4, dw = OmegaHamiltonianTangent(b, 0, eri).tangent_with_shift(
            np.diag(deps), deri, dO)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    # The pole sums' second-order divided differences are (n, n, n) tensors
    # read once each; kept, they held 6.5 GB on 'gate-ramp' (water/cc-pVDZ),
    # and the process kept that size for every later test.
    assert peak < TANGENT_PEAK_BYTES, peak

    def partials_at(h):
        static = None if ham.static is None else ham.static + h * dO
        coupling = QBHamiltonian(ham.mode, ham.coupled, static=static,
                                 switch=ham.switch, ks_block=ham.ks_rule,
                                 frozen=ham.frozen)
        held = types.SimpleNamespace(mo_energy=mf.mo_energy + h * deps)
        at = BSEqbAdjoint(held, eri + h * deri, nocc,
                          screening=surface.screening,
                          bse_tda=surface.bse_tda, qp_orbs=surface.qp_set,
                          pinned=True, seeds=surface.seeds,
                          seed_labels=surface.seed_labels,
                          frozen=surface.qp_frozen, spin=surface.spin,
                          delta=delta + h * np.diag(dO), qp_coupling=coupling)
        gF, G4, w = OmegaHamiltonianTangent(at, 0,
                                            eri + h * deri).partials_with_shift()
        return gF, G4, as_matrix(w)

    diff = {}
    for h in (MO_STEP, MO_STEP / 2):
        p, m = partials_at(h), partials_at(-h)
        diff[h] = [(p[k] - m[k]) / (2 * h) for k in range(3)]
    rich = [(4 * diff[MO_STEP / 2][k] - diff[MO_STEP][k]) / 3
            for k in range(3)]
    eF = np.abs((dgF + dgF.T) - (rich[0] + rich[0].T)).max() / 2
    e4 = np.abs(sym8(dG4) - sym8(rich[1])).max()
    assert eF < 1e-7 * np.abs(rich[0]).max(), eF
    assert e4 < 1e-7 * np.abs(sym8(rich[1])).max(), e4
    if ham.static is not None:
        ew = np.abs(as_matrix(dw) - rich[2]).max()
        assert ew < 1e-7 * np.abs(rich[2]).max(), ew


def test_the_coupled_hessian_is_the_derivative_of_the_force():
    """A_sw on Hartree-Fock (water 6-31G, WIDE): against a Richardson
    difference over 5e-4 and 2.5e-4 Bohr, whose own error is ~3e-9."""
    surface, _, _, _, _, _ = coupled('A_sw', None, 'BSE@GW', 'singlet')
    mol = water('6-31g')
    h = flat(surface.hessian(mol)[0])
    assert np.abs(h - h.T).max() < 1e-10

    def grad_at(k, step):
        coords = mol.atom_coords().copy()
        coords[k // 3, k % 3] += step
        at = mol.set_geom_(coords, unit='Bohr', inplace=False)
        return surface.total_gradient(at)[0].ravel()

    cols = {}
    for step in (5e-4, 2.5e-4):
        cols[step] = np.array([(grad_at(k, step) - grad_at(k, -step))
                               / (2 * step) for k in range(3 * mol.natm)]).T
    rich = (4 * cols[2.5e-4] - cols[5e-4]) / 3
    assert np.abs(h - rich).max() < 2e-8


def test_the_tangent_refuses_a_non_canonical_fock_change():
    _, _, b, eri, _, norb = solved('BSE@GW', 'singlet')
    dF = np.zeros((norb, norb))
    dF[0, 1] = dF[1, 0] = 1e-3
    with pytest.raises(ValueError, match='canonical'):
        OmegaTangent(b, 0, eri).tangent(dF, np.zeros((norb,) * 4))


def test_the_canonical_gauge_keeps_the_fock_matrix_diagonal():
    """Along every coordinate the canonical tangents' Fock change is
    diagonal, and they describe the same orbital motion as the default
    gauge up to rotations inside each side."""
    mol = water('6-31g')
    mf = tight_rhf(mol)
    eri = mo_eri(mf, mol)
    tangents = MOTangents(mf, eri, Numerics())
    canon = tangents.canonical('test')
    nocc = mol.nelectron // 2
    for iatm in range(mol.natm):
        for (U0, _, _, dF0), (U, _, _, dF) in zip(
                tangents.along_fock(iatm), canon.along_fock(iatm)):
            assert np.abs(dF - np.diag(np.diag(dF))).max() < 1e-9
            assert np.allclose(np.diag(dF), np.diag(dF0), atol=1e-10)
            assert np.allclose(U[nocc:, :nocc], U0[nocc:, :nocc])
            assert np.allclose(U + U.T, U0 + U0.T, atol=1e-12)


@pytest.fixture(scope='module')
def s1_water():
    """water/STO-3G, BSE@G0W0@HF, S1 (singlet) and T1 (triplet), with
    their analytic Hessians."""
    mol = water()
    out = {}
    for spin in ('singlet', 'triplet'):
        surface = DenseBSESurface(mol, spin=spin, numerics=Numerics())
        out[spin] = (surface, surface.hessian(mol))
    return mol, out


#: references other than Hartree-Fock with exact integrals: (variant, spin, scf,
#: auxbasis, ground)
REFERENCES = {
    'hf-fitted': ('BSE@GW', 'singlet', df_rhf, AUX, 'rpa'),
    'bhandhlyp-exact': ('BSE@GW', 'singlet', kohn_sham('bhandhlyp'), None,
                        'rpa'),
    'bhandhlyp-fitted': ('BSE@GW', 'triplet',
                         kohn_sham('bhandhlyp', fitted=True), AUX, 'rpa'),
    'pbe0-tda-dft': ('BSEtda@GW', 'singlet', kohn_sham('pbe0'), None,
                     'dft'),
}


@pytest.fixture(scope='module', params=sorted(REFERENCES))
def reference_water(request):
    """water/STO-3G S1 or T1 on a fitted or Kohn-Sham reference, with its
    analytic Hessian."""
    variant, spin, factory, aux, ground = REFERENCES[request.param]
    mol = water()
    surface = DenseBSESurface(mol, variant=variant, spin=spin, scf=factory,
                              auxbasis=aux, ground=ground,
                              numerics=Numerics())
    return mol, surface, surface.hessian(mol)


def flat(h):
    natm = h.shape[0]
    return h.transpose(0, 2, 1, 3).reshape(3 * natm, 3 * natm)


@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
def test_the_hessian_is_the_derivative_of_the_force(s1_water, spin):
    mol, out = s1_water
    surface, (h, energy, info) = out[spin]
    natm = mol.natm

    def grad_at(k, step):
        coords = mol.atom_coords().copy()
        coords[k // 3, k % 3] += step
        at = mol.set_geom_(coords, unit='Bohr', inplace=False)
        return surface.total_gradient(at)[0].ravel()

    cols = {}
    for step in (STEP, STEP / 2):
        cols[step] = np.array([(grad_at(k, step) - grad_at(k, -step))
                               / (2 * step) for k in range(3 * natm)]).T
    rich = (4 * cols[STEP / 2] - cols[STEP]) / 3
    assert np.abs(flat(h) - rich).max() < 1e-6


@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
def test_the_hessian_is_symmetric_and_invariant(s1_water, spin):
    """Symmetry to the linear solves, the translation sum rule, and the
    rotation identity sum_B H_AB (e x R_B) = e x g_A at a general point."""
    mol, out = s1_water
    surface, (h, _, _) = out[spin]
    hf = flat(h)
    scale = np.abs(hf).max()
    assert np.abs(hf - hf.T).max() < 1e-8 * scale
    assert np.abs(h.sum(axis=0)).max() < 1e-8 * scale
    grad = surface.total_gradient(mol)[0]
    coords = mol.atom_coords()
    for axis in np.eye(3):
        # d/dtheta of g_A under a rigid rotation: H acting on axis x R plus
        # the gradient itself turning with the frame
        move = np.cross(axis, coords).ravel()
        lhs = hf @ move
        rhs = np.cross(axis, grad).ravel()
        assert np.abs(lhs - rhs).max() < 1e-8 * scale


def test_the_hessian_on_other_references_is_the_derivative_of_the_force(
        reference_water):
    """Fitted integrals, Kohn-Sham global hybrids with the moving grid, the
    static shift and its weights' tangent, E_KS as the ground state; with the
    identities of `test_the_hessian_is_symmetric_and_invariant` (rotation on
    the grid-free references only)."""
    mol, surface, (h, _, _) = reference_water
    natm = mol.natm

    def grad_at(k, step):
        coords = mol.atom_coords().copy()
        coords[k // 3, k % 3] += step
        at = mol.set_geom_(coords, unit='Bohr', inplace=False)
        return surface.total_gradient(at)[0].ravel()

    cols = {}
    for step in (STEP, STEP / 2):
        cols[step] = np.array([(grad_at(k, step) - grad_at(k, -step))
                               / (2 * step) for k in range(3 * natm)]).T
    rich = (4 * cols[STEP / 2] - cols[STEP]) / 3
    hf = flat(h)
    scale = np.abs(hf).max()
    assert np.abs(hf - rich).max() < 1e-6
    assert np.abs(hf - hf.T).max() < 1e-8 * scale
    assert np.abs(h.sum(axis=0)).max() < 1e-8 * scale
    if hasattr(surface.mean_field(mol)[1], 'grids'):
        # the atomic grids keep their lab-frame orientation: a Kohn-Sham
        # energy is not rotation invariant, so the identity does not hold
        return
    grad = surface.total_gradient(mol)[0]
    coords = mol.atom_coords()
    for axis in np.eye(3):
        lhs = hf @ np.cross(axis, coords).ravel()
        assert np.abs(lhs - np.cross(axis, grad).ravel()).max() \
            < 1e-8 * scale


def test_hessian_vectors_is_the_hessian_applied(s1_water):
    mol, out = s1_water
    surface, (h, _, _) = out['singlet']
    rng = np.random.default_rng(3)
    vectors = rng.normal(size=(3 * mol.natm, 2))
    hv, _, _ = surface.hessian_vectors(vectors, mol)
    assert np.abs(hv - flat(h) @ vectors).max() < 1e-10 * np.abs(h).max()


def test_a_degenerate_root_is_refused():
    """CO's lowest singlet is a Pi pair: its energy is a cusp where a bend
    splits it, with no second derivative."""
    mol = gto.M(atom='C 0 0 0; O 0 0 2.13', unit='Bohr', basis='sto-3g',
                verbose=0)
    surface = DenseBSESurface(mol, variant='BSEtda@GW', numerics=Numerics())
    om = np.sort(surface.excited_states(mol)[0])
    assert om[1] - om[0] < 1e-8
    with pytest.raises(ValueError, match='degenerate excitation energy'):
        surface.hessian(mol)


def test_a_degenerate_orbital_pair_is_refused():
    """CO's pi orbitals are degenerate: no canonical rotation between them."""
    mol = gto.M(atom='C 0 0 0; O 0 0 2.13', unit='Bohr', basis='sto-3g',
                verbose=0)
    mf = tight_rhf(mol)
    tangents = MOTangents(mf, mo_eri(mf, mol), Numerics())
    with pytest.raises(ValueError, match='degenerate within'):
        tangents.canonical('test')


def test_a_solvated_mean_field_is_refused():
    mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
    for solvated in solvated_pair(mol):
        surface = DenseBSESurface(mol, numerics=Numerics())
        with pytest.raises(ValueError, match='reaction-field response'):
            surface.hessian(mol, solvated)
        with pytest.raises(ValueError, match='reaction-field response'):
            surface.hessian_vectors(np.eye(6)[:, :1], mol, solvated)


def test_what_is_not_built_is_refused():
    mol = water()
    surface = DenseBSESurface(mol, scf=kohn_sham('pbe0'), numerics=Numerics())
    with pytest.raises(NotImplementedError, match='Kohn-Sham'):
        surface.hessian_vectors(np.eye(9)[:, :1], mol)
