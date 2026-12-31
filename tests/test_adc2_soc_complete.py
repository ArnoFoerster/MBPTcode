"""The complete nuclear derivative of an ADC(2) spin-orbit element
(properties.adc2_spin_vibronic with direct='complete': the response of both
eigenvectors, gradients.adc.ee_element_response, plus the remainder D).

Twisted formaldehyde of test_adc2_derivative_coupling (cc-pVDZ, two frozen
cores, roots to 1e-12 Ha), the Breit-Pauli operator with the exact mean field,
which has no decoupling noise. Checks:

  1. along a fixed direction the derivative of <S1|H_SO|T1> and of
     <S1|H_SO|T2> (T2 above T1: an indefinite solve) equals the central
     difference of the element itself, Richardson over 2e-3, 1e-3 Bohr, to
     FD_BAR; the two-path sum plus D misses it by more than TRUNCATED;
  2. the element the eigenvector adjoint differentiates is the transition
     density's, the adjoint b of each root reproduces it (V = X . b: the
     response's right-hand side has no component along the root), and every
     solve converged;
  3. occupied tiles of two rows give the default tiles' numbers to 1e-10;
  4. two simulated ranks return the same bits, the serial numbers to 1e-9;
  5. a root of the same spin inside COUPLING_GAP_MIN is refused, or NaN under
     below_gap='undefined'; an unknown `direct` is refused;
  6. a root the spectrum does not hold, inside COUPLING_GAP_MIN of the root
     (T3 under n_states=2, or above the highest held root), is seen by the
     solve: on a model operator the gap estimate finds it at 1e-6 Ha and not
     at 1e-2 Ha, a spurious Ritz value nearer zero does not hide it, on the
     molecule the estimate is the held T1-T2 gap in Hartree (t1 applied), and
     such an estimate refuses, or gives NaN;
  7. every simulated rank hands the operator the same blocks during the
     response, even where its right-hand side differs by a few ulp (the solve
     runs on rank 0, ee_ri_fold.drive). Real ranks: test_adc2_soc_complete_mpi.

Run: python -m pytest tests/test_adc2_soc_complete.py
"""
import numpy as np
import pytest
from pyscf import gto

from src.Base.utils.parallel.simulated_comm import run_simulated
from src.Base.numerics.constants import COUPLING_GAP_MIN
from src.SingleReference.ADC.eeADC.ee_ri_fold import RIFoldADC2
from src.SingleReference.ADC.eeADC.ee_vector_adjoint import vector_adjoint
from src.gradients.adc import ee_element_response as eer
from src.gradients.adc.ee_element_response import element_response, solve_response
from src.properties import spin_orbit as so
from src.properties.adc2_spin_vibronic import adc2_spin_vibronic
from tests import adc2_transport as tr
from tests.test_adc2_derivative_coupling import (BASIS, GEOM, S1, S2, SMALL_TILES, STEPS, T1,
                                                 T2, spectrum)
from tests.test_adc2_spin_vibronic import BREIT_PAULI, tight_spectrum

FD_BAR = 1e-5
TRUNCATED = 1e-2
PATHS = {T1: ((S2,), (T2,)), T2: ((S2,), (T1,))}


def h_active(sp):
    h = so.soc_operator_mo(sp.mf, sp.mol, **so.declared_operator(BREIT_PAULI))
    return h[:, sp.frozen:, sp.frozen:]


def element(sp, triplet):
    h = so.soc_operator_mo(sp.mf, sp.mol, **so.declared_operator(BREIT_PAULI))
    return so.density_vector(h, sp.transition_density(S1, triplet)[1])


def weights(sp):
    return [2.0 * h for h in h_active(sp)]


@pytest.fixture(scope='module')
def case():
    mol = gto.M(atom=GEOM, basis=BASIS, verbose=0)
    return mol, spectrum(mol)


@pytest.fixture(scope='module')
def differences(case):
    """{triplet: (3,)} the central difference of <S1|H_SO|triplet>."""
    mol, spec = case
    u = tr.direction(mol.natm)
    v0 = {t: element(spec, t) for t in (T1, T2)}
    fd = {t: {} for t in v0}
    for h in STEPS:
        side = {}
        for sign in (1.0, -1.0):
            sp = spectrum(tr.displaced(mol, u, sign * h))
            for t, ref in v0.items():
                v = element(sp, t)
                side[t, sign] = v if v @ ref > 0 else -v
        for t in v0:
            fd[t][h] = (side[t, 1.0] - side[t, -1.0]) / (2.0 * h)
    return u, {t: tr.richardson(f, STEPS) for t, f in fd.items()}


@pytest.mark.parametrize('triplet', [T1, T2])
def test_complete_is_the_element_s_derivative(case, differences, triplet):
    _, spec = case
    u, fd = differences
    singlets, triplets = PATHS[triplet]
    out = adc2_spin_vibronic(spec, S1, triplet, singlets, triplets, direct='complete',
                             numerics=BREIT_PAULI)
    got = np.einsum('ax,axe->e', u, out['dv_cart'])
    norm = np.linalg.norm(fd[triplet])
    err = np.linalg.norm(got - fd[triplet]) / norm
    paths = np.einsum('ax,axe->e', u, sum(out['paths'].values()) + out['direct'])
    truncated = np.linalg.norm(paths - fd[triplet]) / norm
    print(f'{triplet}: complete {err:.2e}, two paths + D {truncated:.2e} of |dV| {norm:.3e}')
    assert err < FD_BAR
    assert truncated > TRUNCATED
    assert out['model'] == 'complete' and out['flags'] == []


def test_value_and_tiles(case):
    _, spec = case
    whole, info = element_response(spec, S1, T1, weights(spec))
    v = element(spec, T1)
    assert np.abs(info['value'] - v).max() < 1e-12 * np.abs(v).max()
    assert all(all(r['converged']) for r in info['response'].values())
    # V = X . b: y . rhs = (X . b - V) / sqrt(t1), b from the adjoint's own formulas
    roots = {k: spec.root(k) for k in (S1, T1)}
    adj = vector_adjoint(roots, (S1, T1), weights(spec), numerics=spec.numerics)
    for (key, _), side in adj.items():
        y = np.asarray(roots[key][1], float).ravel()
        y = y / np.linalg.norm(y)
        assert abs(y @ side.rhs) < 1e-10 * (abs(side.value) + np.linalg.norm(side.rhs))
    numerics = spec.numerics
    spec.numerics = SMALL_TILES
    try:
        tiled, _ = element_response(spec, S1, T1, weights(spec))
    finally:
        spec.numerics = numerics
    assert np.abs(whole - tiled).max() < 1e-10 * np.abs(whole).max()


def test_two_ranks(case):
    mol, _ = case
    spec = tight_spectrum(mol)
    serial, _ = element_response(spec, S1, T1, weights(spec))

    def rank(comm):
        sp = tight_spectrum(mol)
        return element_response(sp, S1, T1, weights(sp))[0]
    a, b = run_simulated(rank, 2)
    assert np.array_equal(a, b)
    # the roots' signs are each solve's own
    assert min(np.abs(a - serial).max(), np.abs(a + serial).max()) < 1e-9 * np.abs(serial).max()


def test_refusals(case):
    _, spec = case
    with pytest.raises(ValueError, match='complete'):
        adc2_spin_vibronic(spec, S1, T1, direct='whole', numerics=BREIT_PAULI)
    held = spec.omega['triplet'].copy()
    spec.omega['triplet'][1] = held[0] + 1e-6
    try:
        with pytest.raises(RuntimeError, match='COUPLING_GAP_MIN'):
            element_response(spec, S1, T1, weights(spec))
        with pytest.warns(RuntimeWarning, match='not defined'):
            out, info = element_response(spec, S1, T1, weights(spec), below_gap='undefined')
    finally:
        spec.omega['triplet'][:] = held
    assert info['undefined'] and np.isnan(out).all()


class _Model:
    """A fixed symmetric A_eff (no doubles, t1 = 1) for solve_response."""
    comm = None

    def __init__(self, A):
        self.A, self.delta = A, np.diag(A).copy()

    def apply(self, U, omegas=None):
        return self.A @ U, None

    def doubles_dot(self, ur, wr, us, ws):
        return 0.0


@pytest.mark.parametrize('gap, near', [(1e-6, True), (1e-2, False)])
def test_a_root_not_held_is_seen(gap, near):
    rng = np.random.default_rng(7)
    n = 12
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    omega = 0.3
    e = np.array([omega, omega + gap] + list(0.5 + 0.1 * np.arange(n - 2)))
    A = (q * e) @ q.T
    z, info = solve_response(_Model(A), q[:, 0], omega, rng.standard_normal((n, 2)))
    assert info['converged'].all()
    if near:
        assert 0.5 * gap <= info['near_gap'] < COUPLING_GAP_MIN
    else:
        assert info['near_gap'] >= COUPLING_GAP_MIN


def test_a_spurious_ritz_value_does_not_hide_a_near_root():
    # A_eff - omega in its eigenbasis; e_5 plays y. V holds the root at 5e-5
    # and a spurious pair at Ritz value 0 with residual 0.5
    A = np.diag([5e-5, -0.5, 0.5, 1.0, 2.0, 0.0])
    e = np.eye(6)
    V = np.column_stack([e[:, 0], (e[:, 1] + e[:, 2]) / np.sqrt(2.0)])
    got = eer._near_gap(_Model(A), V, A @ V, 0.3)
    assert 5e-5 * (1 - 1e-12) <= got < COUPLING_GAP_MIN


def test_the_gap_estimate_is_in_hartree(case):
    """T1's response with T2's singles as the start: t1 times the Ritz value
    is the T1-T2 gap to first order (an inverted t1 moves it by 1 / t1^2)."""
    _, spec = case
    op, y, omega, _ = spec.root(T1)
    y = np.asarray(y, float).ravel()
    y = y / np.linalg.norm(y)
    y2 = np.asarray(spec.root(T2)[1], float).ravel()
    rhs = np.random.default_rng(3).standard_normal((y.size, 1))
    _, info = solve_response(op, y, omega, rhs, start=y2[:, None])
    gap = abs(float(spec.omega['triplet'][1] - spec.omega['triplet'][0]))
    assert info['converged'].all()
    assert 0.9 * gap <= info['near_gap'] <= 1.1 * gap, (info['near_gap'], gap)


def test_a_near_root_not_held_is_refused(case, monkeypatch):
    _, spec = case
    monkeypatch.setattr(eer, '_near_gap', lambda *a: 1e-6)
    with pytest.raises(RuntimeError, match='COUPLING_GAP_MIN'):
        element_response(spec, S1, T1, weights(spec))
    with pytest.warns(RuntimeWarning, match='not defined'):
        out, info = element_response(spec, S1, T1, weights(spec), below_gap='undefined')
    assert info['undefined'] and np.isnan(out).all()


def test_every_rank_applies_the_same_blocks(case, monkeypatch):
    mol, _ = case
    blocks = {0: [], 1: []}
    apply, adjoint = RIFoldADC2.apply, eer.vector_adjoint

    def recorded(self, U, omegas=None):
        if self.comm is not None:
            blocks[self.comm.Get_rank()].append(np.array(U, copy=True))
        return apply(self, U, omegas)

    def drifted(roots, pair, w, *, numerics):
        out = adjoint(roots, pair, w, numerics=numerics)
        comm = next(iter(roots.values()))[0].comm
        if comm.Get_rank() == 0:
            return out
        rng = np.random.default_rng(0)
        return {k: v._replace(rhs=v.rhs * (1.0 + 4.0 * np.finfo(float).eps
                                           * rng.choice([-1.0, 1.0], v.rhs.size)))
                for k, v in out.items()}

    monkeypatch.setattr(RIFoldADC2, 'apply', recorded)
    monkeypatch.setattr(eer, 'vector_adjoint', drifted)

    def rank(comm):
        sp = tight_spectrum(mol)
        w = weights(sp)
        blocks[comm.Get_rank()].clear()        # the root solve's own products
        return eer.element_response(sp, S1, T1, w)[0]

    run_simulated(rank, 2)
    a, b = blocks[0], blocks[1]
    assert a and len(a) == len(b)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
