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
     density's, and every solve converged;
  3. occupied tiles of two rows give the default tiles' numbers to 1e-10;
  4. two simulated ranks return the same bits, the serial numbers to 1e-9;
  5. a root of the same spin inside COUPLING_GAP_MIN is refused, or NaN under
     below_gap='undefined'; an unknown `direct` is refused.

Run: python -m pytest tests/test_adc2_soc_complete.py
"""
import numpy as np
import pytest
from pyscf import gto

from src.Base.utils.parallel.simulated_comm import run_simulated
from src.gradients.adc.ee_element_response import element_response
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
