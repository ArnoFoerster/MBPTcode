"""Analytic derivative couplings between ADC(2) excited states
(gradients.adc.ee_coupling, SingleReference.ADC.eeADC.ee_pair_density).

Formaldehyde, twisted and pyramidalized so that no symmetry zeros a
coupling, cc-pVDZ, DF-RHF on cc-pvdz-jkfit, ADC(2) on cc-pvdz-ri, the two 1s
cores frozen, roots to 1e-12 Ha (residual 1e-11). Checks:

  1. the dense reference and the tiled route (occupied tiles of a few rows)
     give the same couplings to 1e-12 / Bohr (T2-T1 and S2-S1);
  2. the pair pieces of one root with itself, times its singles weight, are
     its excitation gradient (the ADC(2) force less the MP2 force) to 1e-9
     Ha/Bohr: the interstate seed reduces to the force's;
  3. d_mn = -d_nm;
  4. along a fixed direction, d(T2, T1) and d(S2, S1) equal the central
     difference of <X_m(R0)|X_n(R0 + h u)> of the full ISR eigenvectors
     carried in the symmetric gauge (tests/adc2_transport.py), Richardson
     over h = 2e-3, 1e-3 Bohr, to 1e-5 relative (measured 3e-7 and 1e-9).
     With the doubles part of the pieces left out the same comparison is off
     by 74% (T2-T1) and 6% (S2-S1), with the singles part left out by 26%
     and 94%;
  5. refusals: one root twice, two spins, an SCS-ADC(2) spectrum, a spectrum
     with no correlation fit named.

Run: python -m pytest tests/test_adc2_derivative_coupling.py
"""
import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerics.numerics import Numerics
from src.gradients.adc import ee_coupling
from src.gradients.adc.ee_gradient import adc2_force
from src.gradients.adc.ee_spectrum import adc2_spectrum
from src.gradients.state_models import HFState, MP2State
from src.SingleReference.ADC.eeADC.ee_pair_density import pair_pieces
from tests import adc2_transport as tr

GEOM = 'C 0 0 0.0; O 0.05 -0.03 1.25; H 0.12 0.943 -0.588; H -0.20 -0.943 -0.588'
BASIS, AUX, JK = 'cc-pvdz', 'cc-pvdz-ri', 'cc-pvdz-jkfit'
FROZEN, N_STATES = 2, 3
TIGHT = Numerics(adc={'conv_tol': 1e-12, 'residual_tol': 1e-11})
S1, S2, T1, T2 = ('singlet', 0), ('singlet', 1), ('triplet', 0), ('triplet', 1)
STEPS = (2e-3, 1e-3)
#: tiles of about two occupied rows, so the tiled route sums several tiles
SMALL_TILES = TIGHT.derive('tiles of two occupied rows', layout={'tile_gb': 2e-4})


def make_scf(m):
    mf = scf.RHF(m).density_fit(auxbasis=JK)
    mf.conv_tol, mf.conv_tol_grad, mf.verbose, mf.max_cycle = 1e-14, 1e-10, 0, 200
    return mf


def spectrum(mol, spin_scaling=None, auxbasis=AUX):
    mp2 = MP2State(HFState(mol, make_scf), frozen=FROZEN, auxbasis=auxbasis,
                   numerics=TIGHT, spin_scaling=spin_scaling)
    return adc2_spectrum(mp2, N_STATES)


@pytest.fixture(scope='module')
def case():
    mol = gto.M(atom=GEOM, basis=BASIS, verbose=0)
    return mol, spectrum(mol)


def test_dense_and_tiled_agree(case):
    _, spec = case
    numerics = spec.numerics
    for m, n in ((T2, T1), (S2, S1)):
        dense, _ = ee_coupling.derivative_coupling(spec, m, n, route='dense')
        spec.numerics = SMALL_TILES
        try:
            tiled, _ = ee_coupling.derivative_coupling(spec, m, n, route='tiled')
        finally:
            spec.numerics = numerics
        assert np.abs(dense - tiled).max() < 1e-12, (m, n)
        assert np.abs(dense).max() > 1e-2


def test_diagonal_is_the_excitation_gradient(case):
    mol, spec = case
    ground = adc2_force(spec.mf, mol, 'singlet', ground=True, frozen=FROZEN, auxbasis=AUX,
                        numerics=TIGHT)[0]
    for key in (S1, T1):
        op, y, omega, t1 = spec.root(key)
        y = y / np.linalg.norm(y)
        pp = pair_pieces(op, (y, omega), (y, omega), 'dense', numerics=TIGHT).scaled(t1)
        num = ee_coupling._dense(spec, op, pp, [])
        force = adc2_force(spec.mf, mol, key[0], root=key[1], nroots=N_STATES,
                           frozen=FROZEN, auxbasis=AUX, numerics=TIGHT)[0]
        assert np.abs(num - (force - ground)).max() < 1e-9, key


def test_antisymmetric(case):
    _, spec = case
    d12, _ = ee_coupling.derivative_coupling(spec, T2, T1, route='dense')
    d21, _ = ee_coupling.derivative_coupling(spec, T1, T2, route='dense')
    assert np.abs(d12 + d21).max() < 1e-12


def test_finite_difference_in_the_symmetric_gauge(case):
    mol, spec = case
    u = tr.direction(mol.natm)
    ref = {k: tr.full_state(spec, k) for k in (S1, S2, T1, T2)}
    pairs = ((T2, T1), (S2, S1))
    fd = {p: {} for p in pairs}
    for h in STEPS:
        side = {}
        for sign in (1.0, -1.0):
            sp = spectrum(tr.displaced(mol, u, sign * h))
            Ro, Rv = tr.rotations(spec, sp, FROZEN)
            for m, n in pairs:
                Xn = tr.transported(tr.full_state(sp, n), Ro, Rv)
                follow = tr.inner(ref[n], Xn)
                assert abs(follow) > 0.99
                side[m, n, sign] = np.sign(follow) * tr.inner(ref[m], Xn)
        for p in pairs:
            fd[p][h] = (side[p + (1.0,)] - side[p + (-1.0,)]) / (2.0 * h)
    for m, n in pairs:
        d, _ = ee_coupling.derivative_coupling(spec, m, n)
        analytic = float(np.einsum('ax,ax->', u, d))
        ref_fd = tr.richardson(fd[m, n], STEPS)
        assert abs(analytic - ref_fd) < 1e-5 * abs(ref_fd), (m, n, analytic, ref_fd)


def test_refusals(case):
    mol, spec = case
    with pytest.raises(ValueError, match='two different roots'):
        ee_coupling.derivative_coupling(spec, T1, T1)
    with pytest.raises(ValueError, match='different spin'):
        ee_coupling.derivative_coupling(spec, S1, T1)
    scs = spectrum(mol, spin_scaling='scs')
    with pytest.raises(ValueError, match='SCS-ADC'):
        ee_coupling.derivative_coupling(scs, T2, T1)
    bare = spectrum(mol, auxbasis=None)
    with pytest.raises(ValueError, match='correlation fit'):
        ee_coupling.derivative_coupling(bare, T2, T1)
