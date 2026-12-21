"""The ADC(2) second-order spin-vibronic derivative (properties
.adc2_spin_vibronic): the remainder D of Eq. (1) and its pieces, and the
rate layer's ADC(2) minimum that carries it (photophysics.minimum).

Twisted formaldehyde, cc-pVDZ, DF-RHF on cc-pvdz-jkfit, ADC(2) on
cc-pvdz-ri, the two 1s cores frozen, roots to 1e-12 Ha. Checks:

  1. the two-electron mean-field adjoint (spin_orbit_mean_field
     .mean_field_adjoint): sum P T[dm] = sum A dm for random P and dm, every
     term ('somf', 'amfi', 'ri-somf'), to 1e-12 relative;
  2. the amplitude adjoint (ee_transition_adjoint) against central
     differences of the ISR transition density's weighted sum, on the dense
     spin-blocked route, along random directions of each block of the RI
     factor (ov, oo, vv) and of the orbital energies, a random weight G, to
     1e-6 relative (before the vv weight's ru term was fixed: 168%);
     one occupied tile and tiles of two rows agree to 1e-11;
  3. D against the central difference of the element at the two ISR
     eigenvectors held fixed, carried in the symmetric gauge
     (tests/adc2_transport.py), Richardson over 2e-3, 1e-3 Bohr: with the
     Breit-Pauli operator and the exact SOMF to 1e-5 relative (measured
     1e-6), with the production X2C and RI-SOMF to 3e-3 (measured 6.7e-4,
     the X2C decoupling's noise in the element's own difference);
  4. `from_adc2_spectrum` fills soc_dv_cart (natm, 3, 3) and soc_dv_paths
     {'triplet2', 'singlet2'}, the derivative the complete one (its states
     part plus D; tests/test_adc2_soc_complete.py differentiates it), the rate layer accepts
     the Herzberg-Teller term, and derivatives=False leaves both None;
  5. on two simulated ranks the couplings and D are every rank's same bits
     and the serial tiled route's numbers to 1e-10, both on an SCF converged
     to an orbital gradient of 1e-12 (the serial and the distributed SCF
     stop at different points inside a looser tolerance);
  6. a spectrum folded on another communicator than it was solved on is
     refused before any collective, in both directions (solved serially and
     folded on two simulated ranks; solved on two ranks and folded
     serially): the transition densities, the couplings and D raise, and
     none of them hangs (each call is given REFUSAL_SECONDS).
  7. two pairs of one minimum (S1-T1, S1-T2) share one displaced build of the
     operator per displacement and step (`shared_operator_derivatives`):
     X2C 4N builds and RI-SOMF 4N in place of 8N each, the pairs' operator
     derivatives the bits of `richardson_operator_derivative` on the stacked
     weights (both terms summed, its record passed on), each pair's own call
     within 1e-8 of its norm (measured 2.8e-10: the stacked contraction's
     rounding over the step), and D building that part itself the bits of D
     handed its own call's;
  8. the operator part of D is the Richardson derivative, not one step:
     against an independent Richardson at half the steps it agrees to 1e-4
     of the larger pair's norm (measured 3.5e-5), where the single central
     step of 1e-3 Bohr of the whole operator ADC(2) took before (here
     inline, `_old_single_step`) is off by 4.6e-4 (S1-T1 alone: 3.2e-3 of
     its own norm, against 1.9e-4).

Run: python -m pytest tests/test_adc2_spin_vibronic.py
"""
import threading

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerics.numerics import Numerics
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.gradients.adc import ee_coupling
from src.gradients.adc.ee_spectrum import adc2_spectrum
from src.gradients.state_models import HFState, MP2State
from src.Base.pyscf.spin_orbit_mean_field import mean_field_adjoint, mean_field_term
from src.photophysics.minimum import from_adc2_spectrum
from src.photophysics.rate_models import refused_channels
from src.properties import spin_orbit as so
from src.properties.adc2_spin_vibronic import (ADC2_COMPLETE_PARTS, direct_term,
                                                operator_weight,
                                                shared_operator_derivatives)
from src.SingleReference.ADC.eeADC import ee_transition_density as etd
from src.SingleReference.ADC.eeADC.ee_transition_adjoint import amplitude_adjoint
from tests import adc2_transport as tr
from tests.test_adc2_derivative_coupling import (AUX, BASIS, FROZEN, GEOM, JK, N_STATES,
                                                 SMALL_TILES, TIGHT, spectrum)

S1, T1 = ('singlet', 0), ('triplet', 0)
STEPS = (2e-3, 1e-3)
BREIT_PAULI = Numerics().derive('an operator without the X2C decoupling noise',
                                properties={'soc_one_electron': 'breit-pauli',
                                            'soc_two_electron': 'somf'})


#: a refusal comes before any collective, so it returns at once; a hang does not
REFUSAL_SECONDS = 120.0


@pytest.fixture(scope='module')
def case():
    mol = gto.M(atom=GEOM, basis=BASIS, verbose=0)
    return mol, spectrum(mol)


@pytest.mark.parametrize('term', ['somf', 'amfi', 'ri-somf'])
def test_mean_field_adjoint(case, term):
    mol, _ = case
    rng = np.random.default_rng(3)
    P = rng.normal(size=(mol.nao, mol.nao))
    dm = rng.normal(size=(mol.nao, mol.nao))
    dm = dm + dm.T
    lhs = np.einsum('mn,xmn->x', P, mean_field_term(mol, dm, term))
    rhs = np.einsum('xmn,mn->x', mean_field_adjoint(mol, P, term), dm)
    assert np.abs(lhs - rhs).max() < 1e-12 * np.abs(lhs).max()


def test_amplitude_adjoint(case):
    _, spec = case
    op = spec.root(S1)[0]
    f = op.f
    no, nv = f.no, f.nv
    n = no + nv
    B0, eps0 = etd.factors_of(op), np.concatenate([f.eo, f.ev])
    XS, XT = tr.full_state(spec, S1), tr.full_state(spec, T1)
    rng = np.random.default_rng(1)
    G = rng.normal(size=(n, n))
    roots = {S1: spec.root(S1), T1: spec.root(T1)}
    g_oo, g_vv, GL, Goo, y, X = amplitude_adjoint(roots, (S1, T1), [G], numerics=spec.numerics)[0]
    small = amplitude_adjoint(roots, (S1, T1), [G], numerics=SMALL_TILES)[0]
    for a, b in zip((g_oo, g_vv, GL, Goo, X), (small[0], small[1], small[2], small[3], small[5])):
        assert np.abs(a - b).max() < 1e-11 * max(1.0, np.abs(a).max())

    def value(B, eps):
        ref = etd.reference_from_factors(eps, B, no, ground=False)
        # the alpha block: the spin density of a singlet-triplet pair is twice it
        return 0.5 * float(np.sum(G * etd.transition_density(ref, XS, XT)[1]))
    naux = B0.shape[0]
    for block in ('ov', 'oo', 'vv', 'eo', 'ev'):
        dB, de = np.zeros_like(B0), np.zeros(n)
        if block == 'ov':
            d = rng.normal(size=(naux, no, nv))
            dB[:, :no, no:], dB[:, no:, :no] = d, d.transpose(0, 2, 1)
            pred = np.einsum('iaP,Pia->', GL.reshape(no, nv, naux), d)
        elif block == 'oo':
            d = rng.normal(size=(naux, no, no))
            d = d + d.transpose(0, 2, 1)
            dB[:, :no, :no] = d
            pred = np.einsum('kiP,Pki->', Goo, d)
        elif block == 'vv':
            d = rng.normal(size=(naux, nv, nv))
            d = d + d.transpose(0, 2, 1)
            dB[:, no:, no:] = d
            pred = np.einsum('ka,kbP,Pab->', y, X.reshape(-1, nv, naux), d)
        elif block == 'eo':
            de[:no] = rng.normal(size=no)
            pred = np.einsum('ii,i->', g_oo, de[:no])
        else:
            de[no:] = rng.normal(size=nv)
            pred = np.einsum('aa,a->', g_vv, de[no:])
        h = 1e-5
        fd = (value(B0 + h * dB, eps0 + h * de) - value(B0 - h * dB, eps0 - h * de)) / (2 * h)
        assert abs(pred - fd) < 1e-6 * abs(fd), (block, pred, fd)


@pytest.mark.parametrize('numerics, bar', [(BREIT_PAULI, 1e-5), (Numerics(), 3e-3)])
def test_direct_term_finite_difference(case, numerics, bar):
    mol, spec = case
    term = so.declared_operator(numerics)
    D, _ = direct_term(spec, S1, T1, numerics=numerics)
    u = tr.direction(mol.natm)
    fixed = {k: tr.full_state(spec, k) for k in (S1, T1)}
    fd = {}
    for h in STEPS:
        side = {}
        for sign in (1.0, -1.0):
            sp = spectrum(tr.displaced(mol, u, sign * h))
            Ro, Rv = tr.rotations(spec, sp, FROZEN)
            op = sp.root(S1)[0]
            ref = etd.reference_from_factors(np.concatenate([op.f.eo, op.f.ev]),
                                             etd.factors_of(op), op.f.no, ground=False)
            gamma = etd.transition_density(ref, tr.carried(fixed[S1], Ro, Rv),
                                           tr.carried(fixed[T1], Ro, Rv))[1]
            h_mo = so.soc_operator_mo(sp.mf, sp.mol, **term)[:, FROZEN:, FROZEN:]
            side[sign] = so.density_vector(h_mo, gamma)
        fd[h] = (side[1.0] - side[-1.0]) / (2.0 * h)
    ref_fd = tr.richardson(fd, STEPS)
    analytic = np.einsum('ax,axe->e', u, D)
    assert np.linalg.norm(analytic - ref_fd) < bar * np.linalg.norm(ref_fd)


def test_minimum_carries_the_derivative(case):
    _, spec = case
    m = from_adc2_spectrum(spec, 'R0', 3, numerics=BREIT_PAULI)
    assert m.soc_dv_cart.shape == (spec.mol.natm, 3, 3)
    assert set(m.soc_dv_paths) == {'triplet2', 'singlet2'}
    D, _ = direct_term(spec, S1, T1, numerics=BREIT_PAULI)
    assert m.soc_dv_model == 'complete' and set(m.soc_dv_parts) == set(ADC2_COMPLETE_PARTS)
    assert np.abs(m.soc_dv_cart - m.soc_dv_parts['states'] - D).max() < 1e-14
    assert 'soc_dv_cart' not in refused_channels(m)
    m0 = from_adc2_spectrum(spec, 'R0', 3, derivatives=False, numerics=BREIT_PAULI)
    assert m0.soc_dv_cart is None and m0.soc_dv_paths is None
    assert 'soc_dv_cart' in refused_channels(m0)
    with pytest.raises(ValueError, match='n_states'):
        from_adc2_spectrum(spec, 'R0', 1, numerics=BREIT_PAULI)


def tight_scf(m):
    """The module's DF-RHF converged to an orbital gradient of 1e-12."""
    mf = scf.RHF(m).density_fit(auxbasis=JK)
    mf.conv_tol, mf.conv_tol_grad, mf.verbose, mf.max_cycle = 1e-14, 1e-12, 0, 200
    return mf


def tight_spectrum(mol):
    """The module's spectrum on `tight_scf`."""
    mp2 = MP2State(HFState(mol, tight_scf), frozen=FROZEN, auxbasis=AUX, numerics=TIGHT)
    return adc2_spectrum(mp2, N_STATES)


def test_two_ranks(case):
    """The couplings (the tiled route a fold over ranks takes) and D on two
    simulated ranks: every rank returns the same bits, the serial tiled
    route's numbers to 1e-10 (the roots are solved over the ranks again).

    Both sides solve on `tight_scf`: the serial SCF and the distributed SCF
    of the ranks stop at different points inside the module's orbital
    gradient tolerance of 1e-10, and the orbitals they leave differ by a
    rotation of that size, which moves the couplings past 1e-10. At 1e-12
    the two SCFs agree to about 1e-12 and so do the couplings."""
    mol, _ = case
    spec = tight_spectrum(mol)
    T2, S2 = ('triplet', 1), ('singlet', 1)
    serial_d = ee_coupling.derivative_coupling(spec, T2, T1, route='tiled')[0]
    serial_s = ee_coupling.derivative_coupling(spec, S2, S1, route='tiled')[0]
    serial_D = direct_term(spec, S1, T1, numerics=BREIT_PAULI)[0]

    def rank(comm):
        sp = tight_spectrum(mol)
        return (ee_coupling.derivative_coupling(sp, T2, T1)[0],
                ee_coupling.derivative_coupling(sp, S2, S1)[0],
                direct_term(sp, S1, T1, numerics=BREIT_PAULI)[0])
    outs = run_simulated(rank, 2)
    for a, b in zip(outs[0], outs[1]):
        assert np.array_equal(a, b)
    for got, want in zip(outs[0], (serial_d, serial_s, serial_D)):
        assert np.abs(got - want).max() < 1e-10 * max(1.0, np.abs(want).max()) + 1e-12


def _raised_within(fn, seconds=REFUSAL_SECONDS):
    """The exception `fn()` raised, asserting it returned within `seconds`
    (a fold waiting on ranks that never call would not)."""
    out = {}

    def run():
        try:
            fn()
        except BaseException as exc:            # noqa: BLE001 -- returned to the test
            out['exc'] = exc
    th = threading.Thread(target=run, daemon=True)
    th.start()
    th.join(seconds)
    assert not th.is_alive(), f'no answer within {seconds} s: the fold waits on ranks'
    return out.get('exc')


def _folds(sp):
    T2 = ('triplet', 1)
    return (lambda: sp.transition_density(S1, T1),
            lambda: ee_coupling.derivative_coupling(sp, T2, T1),
            lambda: direct_term(sp, S1, T1, numerics=BREIT_PAULI))


def test_serial_spectrum_refused_on_ranks(case):
    """Solved serially, folded on two simulated ranks: refused, no hang."""
    _, spec = case
    assert spec.solved_on == (1, 0)
    for fold in _folds(spec):
        exc = _raised_within(lambda: run_simulated(lambda comm: fold(), 2))
        assert isinstance(exc, ValueError), exc
        assert 'solved on size 1' in str(exc)


def test_ranked_spectrum_refused_serially(case):
    """Solved on two simulated ranks, folded serially: refused, no hang."""
    mol, _ = case
    ranked = run_simulated(lambda comm: spectrum(mol), 2)
    assert [sp.solved_on for sp in ranked] == [(2, 0), (2, 1)]
    for fold in _folds(ranked[0]):
        exc = _raised_within(fold)
        assert isinstance(exc, ValueError), exc
        assert 'size 1' in str(exc) and 'solved on size 2' in str(exc)


#: A pair's operator part alone against its row of the shared call, of its norm:
#: Richardson contracts the stacked weights in one product, whose rounding the
#: difference divides by its step (measured 2.8e-10, S1-T1).
ALONE_VS_SHARED = 1e-8


def test_pairs_share_the_operator_builds(case, monkeypatch):
    mol, sp = case
    numerics = Numerics()
    term = so.declared_operator(numerics)
    pairs = [(S1, T1), (S1, ('triplet', 1))]
    builds = {'x2c': 0, 'ri-somf': 0}
    real_x2c, real_two = so.one_electron_operator, so.mean_field_term

    def x2c(*args, **kwargs):
        builds['x2c'] += 1
        return real_x2c(*args, **kwargs)

    def two(*args, **kwargs):
        builds['ri-somf'] += 1
        return real_two(*args, **kwargs)
    monkeypatch.setattr(so, 'one_electron_operator', x2c)
    monkeypatch.setattr(so, 'mean_field_term', two)
    shared, record = shared_operator_derivatives(sp, pairs, numerics=numerics)
    assert builds == {'x2c': 4 * 3 * mol.natm, 'ri-somf': 4 * 3 * mol.natm}
    monkeypatch.setattr(so, 'one_electron_operator', real_x2c)
    monkeypatch.setattr(so, 'mean_field_term', real_two)
    dm = sp.mf.make_rdm1()
    P = np.array([operator_weight(sp, *pair) for pair in pairs])
    parts, rich = so.richardson_operator_derivative(mol, dm, P, term, numerics)
    assert record == rich
    both = parts['one_electron'] + parts['two_electron']
    for i, pair in enumerate(pairs):
        assert np.array_equal(shared[pair], both[i]), pair
        own, _ = shared_operator_derivatives(sp, [pair], numerics=numerics)
        assert np.linalg.norm(own[pair] - shared[pair]) <= ALONE_VS_SHARED * np.linalg.norm(shared[pair])
    own, _ = shared_operator_derivatives(sp, [(S1, T1)], numerics=numerics)
    alone, _ = direct_term(sp, S1, T1, numerics=numerics)
    handed, info = direct_term(sp, S1, T1, numerics=numerics, operator=own[S1, T1])
    assert np.array_equal(alone, handed)
    assert np.array_equal(info['operator'], own[S1, T1])


#: The old ADC(2) operator part: one central step of the whole operator.
OLD_STEP = 1e-3
#: The operator part against an independent Richardson, of the larger pair's norm.
RICHARDSON_AGREEMENT = 1e-4


def _old_single_step(mol, dm, P, term):
    """(nw, natm, 3, 3): the operator part as ADC(2) took it before, one
    central difference of the whole operator at OLD_STEP."""
    coords = mol.atom_coords()
    out = np.zeros((len(P), mol.natm, 3, 3))
    for a in range(mol.natm):
        for x in range(3):
            h = []
            for sign in (1.0, -1.0):
                c = coords.copy()
                c[a, x] += sign * OLD_STEP
                h.append(so.soc_operator(so.molecule_at(mol, c), dm, **term))
            d = (h[0] - h[1]) / (2.0 * OLD_STEP)
            out[:, a, x] = np.einsum('xmn,wmn->wx', d, P)
    return out


def test_operator_part_is_the_richardson_derivative(case):
    mol, sp = case
    numerics = Numerics()
    p = numerics.properties
    half = numerics.derive('half the Richardson steps, an independent reference',
                           properties={'soc_operator_step': p.soc_operator_step / 2,
                                       'soc_operator_step_x2c': p.soc_operator_step_x2c / 2})
    pairs = [(S1, T1), (S1, ('triplet', 1))]
    got, record = shared_operator_derivatives(sp, pairs, numerics=numerics)
    assert record['one_electron']['richardson_steps_bohr'] == [
        p.soc_operator_step_x2c, 2 * p.soc_operator_step_x2c]
    ref, _ = shared_operator_derivatives(sp, pairs, numerics=half)
    scale = max(np.linalg.norm(ref[pair]) for pair in pairs)
    for pair in pairs:
        err = np.linalg.norm(got[pair] - ref[pair])
        assert err <= RICHARDSON_AGREEMENT * scale, (pair, err / scale)
    # the old single step fails the same bar
    term = so.declared_operator(numerics)
    P = np.array([operator_weight(sp, *pair) for pair in pairs])
    old = _old_single_step(mol, sp.mf.make_rdm1(), P, term)
    worst = max(np.linalg.norm(old[i] - ref[pair]) for i, pair in enumerate(pairs))
    assert worst > RICHARDSON_AGREEMENT * scale, worst / scale
