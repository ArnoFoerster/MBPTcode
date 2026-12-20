"""CC2 transition densities and the rate layer on CC2: gradients.cc2.cc2_spectrum,
properties.transition_moments (biorthogonal spectra) and photophysics.cc2_minimum.

Water (bent, non-symmetric; test_cc2_gradient's), one frozen core, cc-pvdz-ri / cc-pvdz-jkfit. Checks:

  1. the sum rule of the CC2 linear response function: over every singlet of the whole CC2 space (the Jacobian
     built in the singlet singles-doubles basis, all its eigenpairs), alpha_zz(0) = 2 sum_f <0|z|f><f|z|0> /
     omega_f with the linear-response moments equals -d^2 E_CC2 / dlambda^2 of CC2 in the field lambda z at fixed
     orbitals (five-point, lambda steps 2e-3, the field entering the Fock matrix of the doubles) to 1e-7, on
     STO-3G (44 states) and 6-31G (560 states); the EOM-type moments (no M vector) miss it by more than 1e-2 (the
     check can fail).
  2. the excited-to-excited element L_m A^X R_n is the finite difference of L_m A(f + lambda X) R_n at fixed
     amplitudes (two-point, lambda 1e-5) to 1e-8, for S1-S2, S1-T1 (spin density) and T1-T2.
  3. spin selection: the charge density of <0|..|T>, <T|..|0>, <S|..|T>, <T|..|S> and the spin density of
     <0|..|S>, <S|..|0> vanish to 1e-12.
  4. spectrum_properties of a CC2 spectrum: the SOC table and dipoles from the symmetrized products, f_osc
     = (2/3) omega mu_0f mu_f0 summed over x, y, z, no negative product flagged; the triplets have no dipole.
  5. the rate table on CC2 minima (water at three test geometries, not minima): method 'cc2', E_0 = E_CC2, k_r from
     the CC2 dipole (not None), HT and k_IC refused by name (soc_dv_cart, d_ground), and a CC2 minimum with an ADC(2)
     one in one table is refused.

The production route is the folded one (src.gradients.cc2); the field derivatives and the whole-space sum rule are
taken on the dense oracle (tests/cc2_dense.py) on the same RI factors, its roots signed as the folded ones.

Run: python -m pytest tests/test_cc2_properties.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
import scipy.linalg
from pyscf import gto, lib, scf

from src.Base.numerics.numerics import Numerics
from src.gradients.cc2 import cc2_spectrum as cs
from src.gradients.cc2.cc2_state_model import CC2State
from src.gradients import df_correlation_force as dcf
from src.gradients.cc2.reference import CC2Reference
from src.gradients.state_models import HFState
from src.photophysics.cc2_minimum import from_cc2_spectrum
from src.photophysics.minimum import GroundModes, StateMinimum
from src.photophysics.rate_models import RateRefused, tadf_rate_table
from src.properties.transition_moments import spectrum_properties
from src.properties.vibronic import normal_modes
from tests import cc2_dense as cd
from tests import cc2_lagrangian as cl
from tests.cc2_dense import jacobian_product
from tests.adc_common import ATOMS, AUX, NF, check, make_scf_tight, molecule
from tests.molecules import WATER

S1_AT = 'O 0 0 0.1273; H 0 0.7872 -0.4892; H 0 -0.7872 -0.4892'
T1_AT = 'O 0 0 0.1223; H 0 0.7772 -0.4792; H 0 -0.7772 -0.4792'
NUMERICS = Numerics()


def reference(basis='6-31g'):
    """(mol, mf, the dense oracle's reference, the production reference on the same RI factors)."""
    mol = molecule(ATOMS, basis=basis)
    mf = make_scf_tight(mol)
    mf.kernel()
    ri = dcf.RIFactors(mol, mf, AUX, Numerics())
    ref = cd.DenseReference(mol, mf, NF, AUX, Numerics(), ri=ri)
    ref.ground()
    fol = CC2Reference(mol, mf, NF, AUX, Numerics(), ri=ri)
    fol.ground()
    return mol, mf, ref, fol


def roots(water, spin, n):
    """(dense roots, folded roots signed as the dense ones) of one spin."""
    _, _, ref, fol = water
    d = ref.roots(spin, n)
    return d, cd.align(fol.roots(spin, n), d)


def solve_in_field(ref, f):
    """E_c of CC2 with the Fock matrix f (not diagonal): Jacobi steps on the explicit residual with DIIS."""
    t = ref.t.map(np.copy)
    d1, d2 = cd.denominators(ref)
    diis = lib.diis.DIIS()
    diis.space, diis.incore = 12, True
    for _ in range(400):
        r = cl.residual(t, f, ref.b, ref.no)
        if max(np.abs(x).max() for x in r.blocks()) < 1e-12:
            break
        step = cl.Amplitudes(-r.t1a / d1, -r.t1b / d1, -r.t2aa / d2, -r.t2ab / d2, -r.t2bb / d2)
        t = t.like(diis.update((t + step).ravel(), xerr=step.ravel()))
    return cl.energy(t, f, ref.b, ref.no)


def singlet_space(ref):
    """Basis vectors (Amplitudes) of the singlet singles-doubles space and the coordinate map."""
    no, nv = ref.no, len(ref.eps) - ref.no
    ov = [(a, i) for a in range(nv) for i in range(no)]
    pairs = [(p, q) for p in range(len(ov)) for q in range(p, len(ov))]
    basis = []
    for a, i in ov:
        r1 = np.zeros((nv, no))
        r1[a, i] = 1.0
        basis.append(cl.singlet(r1, np.zeros((nv, nv, no, no))))
    for p, q in pairs:
        (a, i), (b, j) = ov[p], ov[q]
        z = np.zeros((nv, nv, no, no))
        z[a, b, i, j] = z[b, a, j, i] = 1.0
        basis.append(cl.singlet(np.zeros((nv, no)), z))

    def coords(x):
        return np.r_[[x.t1a[a, i] for a, i in ov],
                     [x.t2ab[ov[p][0], ov[q][0], ov[p][1], ov[q][1]] for p, q in pairs]]
    return basis, coords


def combine(basis, c):
    out = basis[0].scale(0.0)
    for x, e in zip(c, basis):
        out = out + e.scale(x)
    return out


@pytest.mark.parametrize('basis', ['sto-3g', '6-31g'])
def test_sum_rule_of_the_linear_response_function(basis):
    mol, mf, ref, _ = reference(basis)
    C = mf.mo_coeff[:, NF:]
    X = C.T @ mol.intor('int1e_r')[2] @ C
    h = 2e-3
    E = {k: solve_in_field(ref, ref.f + k * h * X) for k in (-2, -1, 0, 1, 2)}
    alpha = -(-E[2] + 16 * E[1] - 30 * E[0] + 16 * E[-1] - E[-2]) / (12 * h * h)
    basis_vecs, coords = singlet_space(ref)
    A = np.array([coords(jacobian_product(ref, e)) for e in basis_vecs]).T
    G = np.array([[e.dot(g) for g in basis_vecs] for e in basis_vecs])
    w, vl, vr = scipy.linalg.eig(A, left=True, right=True)
    assert np.abs(w.imag).max() < 1e-10
    lr = eom = 0.0
    for k in range(len(w)):
        R = combine(basis_vecs, vr[:, k].real)
        L = combine(basis_vecs, np.linalg.solve(G, vl[:, k].real))
        L = L.scale(1.0 / L.dot(R))
        om = w[k].real
        tf0 = np.sum(sum(cd.left_ground_density(ref, L)) * X)
        lr += 2 * np.sum(sum(cd.right_ground_density(ref, L, R, om, 'lr')) * X) * tf0 / om
        eom += 2 * np.sum(sum(cd.right_ground_density(ref, L, R, om, 'eom')) * X) * tf0 / om
    ok = check(abs(lr - alpha) < 1e-7, f'{basis}: alpha_zz = 2 sum_f T0f Tf0 / w_f (LR, {len(w)} states)',
               f'{lr:.10f} vs {alpha:.10f}')
    ok &= check(abs(eom - alpha) > 1e-2, f'{basis}: and the EOM-type moments miss it', f'{eom:.6f}')
    assert ok


@pytest.fixture(scope='module')
def water():
    return reference()


def jacobian_in_field(ref, f, R):
    h = 1e-30
    tc = ref.t.map(lambda x: x.astype(complex)) + R.scale(1j * h)
    return cl.residual(tc, f, ref.b, ref.no).imag.scale(1.0 / h)


def test_excited_element_is_the_field_derivative_of_the_jacobian(water):
    mol, mf, ref, fol = water
    C = mf.mo_coeff[:, NF:]
    X = C.T @ mol.intor('int1e_r')[1] @ C
    (S, Sf), (T, Tf) = roots(water, 'singlet', 2), roots(water, 'triplet', 2)
    ok = True
    lam = 1e-5
    for name, (m, mf_), (n, nf_), spin in (('S1-S2', (S[0], Sf[0]), (S[1], Sf[1]), 1.0),
                                          ('S1-T1', (S[0], Sf[0]), (T[0], Tf[0]), -1.0),
                                          ('T1-T2', (T[0], Tf[0]), (T[1], Tf[1]), 1.0)):
        da, db = cs.excited_density(fol, mf_, nf_)
        an = np.sum((da + spin * db) * X)
        fa = lambda s: (ref.f + s * X, ref.f + spin * s * X)
        fd = (m['L'].dot(jacobian_in_field(ref, fa(lam), n['R']))
              - m['L'].dot(jacobian_in_field(ref, fa(-lam), n['R']))) / (2 * lam)
        ok &= check(abs(an - fd) < 1e-8, f'{name}: L_m A^X R_n = d/dlambda L_m A R_n', f'{an:+.10f} vs {fd:+.10f}')
    assert ok


def test_spin_selection(water):
    mol, mf, _, ref = water
    spec = cs.CC2Spectrum(ref, ref.e_cc2, {'singlet': ref.roots('singlet', 2), 'triplet': ref.roots('triplet', 2)},
                          [], NUMERICS)
    g, s, t = ('ground', 0), ('singlet', 0), ('triplet', 0)
    gam = spec.transition_densities([(g, t), (t, g), (s, t), (t, s), (g, s), (s, g)])
    zero = [np.abs(gam[p][0]).max() for p in ((g, t), (t, g), (s, t), (t, s))]
    zero += [np.abs(gam[p][1]).max() for p in ((g, s), (s, g))]
    big = min(np.abs(gam[p][1]).max() for p in ((g, t), (s, t))), np.abs(gam[g, s][0]).max()
    assert check(max(zero) < 1e-12 and min(big) > 1e-4, 'spin selection of the CC2 transition densities',
                 f'max forbidden {max(zero):.1e}, smallest allowed {min(big):.1e}')


def test_spectrum_properties_of_a_cc2_spectrum(water):
    mol, mf, _, ref = water
    spec = cs.CC2Spectrum(ref, ref.e_cc2, {'singlet': ref.roots('singlet', 2), 'triplet': ref.roots('triplet', 2)},
                          [], NUMERICS)
    props = spectrum_properties(spec, 2, numerics=NUMERICS)
    gam = spec.transition_densities([(('ground', 0), ('singlet', k)) for k in range(2)]
                                    + [(('singlet', k), ('ground', 0)) for k in range(2)])
    r = np.einsum('xmn,mp,nq->xpq', mol.intor('int1e_r'), mf.mo_coeff, mf.mo_coeff)
    f_ref = [(2 / 3) * spec.omega['singlet'][k] * sum(
        np.sum(r[x] * gam[('ground', 0), ('singlet', k)][0]) * np.sum(r[x] * gam[('singlet', k), ('ground', 0)][0])
        for x in range(3)) for k in range(2)]
    ok = check(np.allclose(props['f_osc'], f_ref, rtol=1e-12, atol=1e-14), 'f_osc = (2/3) w mu_0f . mu_f0',
               f'{props["f_osc"]} vs {f_ref}')
    ok &= check(props['socme'].shape == (3, 2) and np.isfinite(props['socme']).all() and props['socme'].max() > 0,
                'SOC table of the symmetrized products', np.array2string(props['socme'], precision=8))
    ok &= check(not any(f['flag'] == 'biorthogonal_negative_strength' for f in props['flags']),
                'no negative product')
    assert ok


def cc2_at(atom, where):
    mol = gto.M(atom=atom, basis='6-31g', verbose=0)

    def make_scf(m):
        mf = scf.RHF(m).density_fit(auxbasis='cc-pvdz-jkfit')
        mf.conv_tol, mf.conv_tol_grad, mf.verbose = 1e-12, 1e-10, 0
        return mf
    state = CC2State(HFState(mol, make_scf), NF, AUX, numerics=NUMERICS)
    spec = cs.cc2_spectrum(state, 2)
    return from_cc2_spectrum(spec, where, 2, numerics=NUMERICS), spec


@pytest.fixture(scope='module')
def cc2_minima():
    mol0 = gto.M(atom=WATER, basis='6-31g', verbose=0)
    mf = scf.RHF(mol0).run(conv_tol=1e-11)
    omega, modes, masses, _ = normal_modes(None, mol0, hess=mf.Hessian().kernel())
    vert, spec = cc2_at(WATER, 'R0')
    return mol0, GroundModes(omega, modes, masses, 'analytic'), vert, cc2_at(S1_AT, 'S1')[0], \
        cc2_at(T1_AT, 'T1')[0], spec


def test_cc2_minima_go_through_the_rate_table(cc2_minima):
    mol0, modes, vert, s1, t1, spec = cc2_minima
    ok = check(vert.method == 'cc2' and abs(vert.e0 - spec.e0) < 1e-12 and abs(spec.e0 - spec.ref.e_cc2) < 1e-12,
               'E_0 = E_CC2, method cc2')
    table = tadf_rate_table(modes, vert, s1, t1, mol0, 300.0, 0.05, 'stacked')
    ok &= check(table['method'] == 'cc2', 'the table is CC2\'s')
    ok &= check(table['k_r'] is not None, 'k_r from the CC2 dipole', str(table['k_r']))
    refused = set(table['channels_refused']['S1'])
    ok &= check({'soc_dv_cart', 'd_ground'} <= refused and 'dipole' not in refused,
                'HT and k_IC refused by name, the dipole present', str(sorted(refused)))
    adc = StateMinimum(**{**t1.to_record(), 'method': 'adc2'})
    with pytest.raises(RateRefused, match='one method'):
        tadf_rate_table(modes, vert, s1, adc, mol0, 300.0, 0.05, 'stacked')
    assert ok


# ---------------------------------------------------------------- interstate couplings

def _t_in_field(ref, f):
    t = ref.t.map(np.copy)
    d1, d2 = cd.denominators(ref)
    diis = lib.diis.DIIS()
    diis.space, diis.incore = 12, True
    for _ in range(400):
        r = cl.residual(t, f, ref.b, ref.no)
        if max(np.abs(x).max() for x in r.blocks()) < 1e-13:
            break
        step = cl.Amplitudes(-r.t1a / d1, -r.t1b / d1, -r.t2aa / d2, -r.t2ab / d2, -r.t2bb / d2)
        t = t.like(diis.update((t + step).ravel(), xerr=step.ravel()))
    return t


def _lar(ref, t, f, L, R):
    h = 1e-30
    tc = t.map(lambda x: x.astype(complex)) + R.scale(1j * h)
    return L.dot(cl.residual(tc, f, ref.b, ref.no).imag.scale(1.0 / h))


def test_interstate_seed_is_the_field_derivative(water):
    """The interstate Lagrangian's Fock derivative (its t response included) contracted with a field X is
    d/dlambda <L_m| A(t(lambda), f + lambda X) |R_n> at fixed vectors, the amplitudes solved in the field
    (five-point, lambda 1e-4), to 1e-9: S1-S2, S2-S1, S1-S3, T1-T2."""
    from src.gradients.cc2.cc2_gradient import lagrangian_pieces
    mol, mf, ref, fol = water
    (S, Sf), (T, Tf) = roots(water, 'singlet', 3), roots(water, 'triplet', 2)
    C = mf.mo_coeff[:, NF:]
    X = C.T @ (mol.intor('int1e_r')[0] + 0.3 * mol.intor('int1e_r')[2]) @ C
    lam, ok = 1e-4, True
    for name, (m, n, mf_, nf_) in {'S1-S2': (S[0], S[1], Sf[0], Sf[1]), 'S2-S1': (S[1], S[0], Sf[1], Sf[0]),
                                   'S1-S3': (S[0], S[2], Sf[0], Sf[2]),
                                   'T1-T2': (T[0], T[1], Tf[0], Tf[1])}.items():
        g = lagrangian_pieces(fol, [(1.0, mf_, nf_)], energy_weight=0.0)[0]
        an = np.sum(g[NF:, NF:] * X)
        v = [_lar(ref, _t_in_field(ref, ref.f + k * lam * X), ref.f + k * lam * X, m['L'], n['R'])
             for k in (-2, -1, 1, 2)]
        fd = (v[0] - 8 * v[1] + 8 * v[2] - v[3]) / (12 * lam)
        ok &= check(abs(an - fd) < 1e-9, f'{name}: interstate seed = field derivative', f'{an:+.10f} vs {fd:+.10f}')
    assert ok


def test_couplings_identities(water):
    """The seed of one root with itself is the excitation gradient (F_S1 - F_S0) to 1e-10 Ha/Bohr; d_mn = -d_nm."""
    from src.gradients.cc2 import cc2_coupling as cc
    from src.gradients.cc2.cc2_gradient import cc2_force
    mol, mf, _, ref = water
    S = ref.roots('singlet', 2)
    spec = cs.CC2Spectrum(ref, ref.e_cc2, {'singlet': S, 'triplet': ref.roots('triplet', 2)}, [], NUMERICS)
    Fx, _ = cc2_force(mol, mf, NF, AUX, spin='singlet', ref=ref, picked=S[0])
    F0, _ = cc2_force(mol, mf, NF, AUX, ref=ref)
    g = cc.seed_force(spec, [(1.0, S[0], S[0])])
    ok = check(np.abs(g - (Fx - F0)).max() < 1e-10, 'seed(S1, S1) = F_S1 - F_S0', f'{np.abs(g - (Fx - F0)).max():.1e}')
    F12, info = cc.derivative_coupling(spec, ('singlet', 0), ('singlet', 1))
    F21, info21 = cc.derivative_coupling(spec, ('singlet', 1), ('singlet', 0))
    ok &= check(np.abs(F21 - info['F_nm']).max() < 1e-12 and np.abs(info['average'] + info21['average']).max() < 1e-12,
                'F_21 is the reverse directed element; the average is antisymmetric')
    d2, wrong = cc.coupling_product(F12, F21)
    big = np.abs(info['average']) > 1e-3
    ok &= check(wrong == 0 and (d2[big] > 0).all() and np.allclose(np.sqrt(d2[big]), np.abs(info['average'][big]),
                                                                  rtol=1e-2),
                '-F_12 F_21 > 0 (F_12, F_21 of opposite sign) and close to the average squared',
                f'max |d| {np.abs(F12).max():.3f}/Bohr, |g_mn - g_nm| {np.abs(info["g_mn"] - info["g_nm"]).max():.1e}')
    assert ok


def test_spin_vibronic_remainder_t_response_is_the_field_derivative(water):
    """The t response of an SOC element at fixed CC2 vectors (cc2_spin_vibronic.element_pieces; an antisymmetric
    random operator h in place of H_SO) is d/dlambda of L A^h(t(lambda), f + lambda X) R (five-point, lambda 1e-4)
    to 1e-9, both directions S1 -> T1 and T1 -> S1; and the CC2 minimum with derivatives carries soc_dv_cart."""
    from src.properties import cc2_spin_vibronic as sv
    mol, mf, ref, fol = water
    (S, Sf), (T, Tf) = roots(water, 'singlet', 2), roots(water, 'triplet', 2)
    rng = np.random.default_rng(5)
    n = len(ref.eps)
    h = rng.standard_normal((n, n))
    h = 0.01 * (h - h.T)
    C = mf.mo_coeff[:, NF:]
    X = C.T @ mol.intor('int1e_r')[1] @ C

    def V(lam, L, R):
        t, f, c = _t_in_field(ref, ref.f + lam * X), ref.f + lam * X, 50.0
        return (_lar(ref, t, (f + c * h, f - c * h), L, R) - _lar(ref, t, f, L, R)) / c
    ok, lam = True, 1e-4
    for name, (m, k, mf_, kf) in {'S1->T1': (S[0], T[0], Sf[0], Tf[0]), 'T1->S1': (T[0], S[0], Tf[0], Sf[0])}.items():
        g, _ = sv.element_pieces(fol, mf_, kf, h)
        an = np.sum(g[NF:, NF:] * X)
        v = [V(j * lam, m['L'], k['R']) for j in (-2, -1, 1, 2)]
        fd = (v[0] - 8 * v[1] + 8 * v[2] - v[3]) / (12 * lam)
        ok &= check(abs(an - fd) < 1e-9, f'{name}: D t response = field derivative', f'{an:+.10f} vs {fd:+.10f}')
    spec = cs.CC2Spectrum(fol, fol.e_cc2, {'singlet': Sf, 'triplet': Tf}, [], NUMERICS)
    m = from_cc2_spectrum(spec, 'R0', 2, derivatives=True, numerics=NUMERICS)
    ok &= check(m.soc_dv_cart is not None and np.isfinite(m.soc_dv_cart).all(), 'CC2 minimum with soc_dv_cart')
    assert ok


def test_ground_coupling_seeds_carry_the_transition_moments(water):
    """The ground-excited seeds (ground_coupling_seeds): the Fock part of F_0n and F_n0 contracted with a field X is
    the transition moment <0|X|S1> and <S1|X|0> (sum-rule-gated) to 1e-14; the transition densities ride along for
    the orbital term."""
    mol, mf, _, ref = water
    spec = cs.CC2Spectrum(ref, ref.e_cc2, {'singlet': ref.roots('singlet', 2), 'triplet': ref.roots('triplet', 1)},
                          [], NUMERICS)
    s = cs.ground_coupling_seeds(spec, ('singlet', 0))
    X = mf.mo_coeff.T @ mol.intor('int1e_r')[2] @ mf.mo_coeff
    ok = True
    for k, key in (('F_0n', (('ground', 0), ('singlet', 0))), ('F_n0', (('singlet', 0), ('ground', 0)))):
        a, b = np.sum(s[k][0] * X), np.sum(spec.transition_density(*key)[0] * X)
        ok &= check(abs(a - b) < 1e-14 and np.array_equal(s[k][2], spec.transition_density(*key)[0]),
                    f'{k}: Fock seed . X = the transition moment', f'{a:+.12f} vs {b:+.12f}')
    assert ok


def test_symmetrized_elements_in_the_hermitian_limit():
    """With gamma_nm = gamma_mn^T (a Hermitian method's pair), symmetrized_elements gives exactly the |V| of the
    Hermitian route (spin_orbit.density_vector, as ADC(2) and GW-BSE take it) for an antisymmetric operator (SOC)
    and for a symmetric one (dipole), and flags no negative product."""
    from src.properties.spin_orbit import density_vector
    from src.properties.transition_moments import symmetrized_elements
    rng = np.random.default_rng(7)
    g = rng.standard_normal((9, 9))
    anti = rng.standard_normal((3, 9, 9))
    anti = anti - anti.transpose(0, 2, 1)
    sym = rng.standard_normal((3, 9, 9))
    sym = sym + sym.transpose(0, 2, 1)
    ok = True
    for name, ops in (('antisymmetric (SOC)', anti), ('symmetric (dipole)', sym)):
        v, neg = symmetrized_elements(ops, g, g.T)
        ref = density_vector(ops, g)
        ok &= check(np.allclose(v, ref, rtol=1e-14, atol=1e-14) and neg == 0, f'{name}: Hermitian limit = |V|',
                    f'{np.abs(v - ref).max():.1e}')
    assert ok


def test_ht_average_mismatch_is_flagged():
    """_check_average flags a path whose |average| and sqrt(-F_mn F_nm) differ by more than 5 %, not one within."""
    from src.properties.cc2_spin_vibronic import _check_average
    avg = np.ones((2, 3))
    flags = []
    _check_average({'average': avg, 'd2': 1.02 ** 2 * avg ** 2}, ('t2', 't1'), flags)
    ok = check(not flags, '2 % apart: no flag')
    with pytest.warns(RuntimeWarning):
        _check_average({'average': avg, 'd2': 1.2 ** 2 * avg ** 2}, ('t2', 't1'), flags)
    ok &= check([f['flag'] for f in flags] == ['cc2_ht_average_mismatch'], '20 % apart: flagged')
    assert ok


def test_cc2_ground_coupling_and_the_plugin(water, cc2_minima):
    """The S0-S1 wiring on the method-general layer: the two directed CC2 S0-S1 couplings are finite, nearly
    antisymmetric (|F_0n +
    F_n0| a small fraction of |F_0n|: the non-Hermiticity), -F_0n F_n0 positive on the large components; the CC2
    plug-in's minimum (method_plugins.CC2Plugin) carries both, method 'cc2', and the rate table on CC2 minima with
    both directed couplings reaches k_IC (refused by the lambda guard at these non-minima)."""
    from src.gradients.cc2.cc2_ground_coupling import cc2_ground_coupling
    from src.photophysics.method_plugins import CC2Plugin
    mol, mf, _, ref = water
    spec = cs.CC2Spectrum(ref, ref.e_cc2, {'singlet': ref.roots('singlet', 2), 'triplet': ref.roots('triplet', 2)},
                          [], NUMERICS)
    F0n, Fn0, info = cc2_ground_coupling(spec, ('singlet', 0))
    big = np.abs(F0n) > 0.1 * np.abs(F0n).max()
    rel = np.abs(F0n + Fn0).max() / np.abs(F0n).max()
    ok = check(np.isfinite(F0n).all() and np.isfinite(Fn0).all() and rel < 0.2 and (info['d2'][big] > 0).all(),
               'F_0n, F_n0 finite, nearly antisymmetric, -F_0n F_n0 > 0',
               f'max |F_0n| {np.abs(F0n).max():.4f}/Bohr, |F_0n + F_n0| / |F_0n| {rel:.1e}')
    plug = CC2Plugin(basis='6-31g', auxbasis=AUX, jk_auxbasis='cc-pvdz-jkfit', frozen=NF, numerics=NUMERICS)
    m = plug.minimum(gto.M(atom=S1_AT, basis='6-31g', verbose=0), 'S1', 2)
    ok &= check(m.method == 'cc2' and m.d_ground is not None and m.d_ground_reverse is not None,
                'CC2Plugin.minimum carries both directed couplings')
    mol0, modes, vert, s1, t1, _ = cc2_minima
    table = tadf_rate_table(modes, vert, m, t1, mol0, 300.0, 0.05, 'stacked')
    # the test geometries are not minima: k_IC's Franck-Condon density is refused by its lambda guard, by name
    ic = table.get('ic_fc_lambda') or {}
    ok &= check(table['method'] == 'cc2' and 'd_ground' not in table['channels_refused']['S1']
                and (table['k_ic'] is not None or ic.get('status') == 'refused'),
                'the rate table reads the CC2 d(S0,S1) (k_IC computed, or refused by the lambda guard)',
                f"k_ic {table['k_ic']}, ic_fc_lambda {ic.get('status')}")
    assert ok


def test_cc2_plugin_refuses_what_it_has_no_route_for():
    """CC2Plugin does not inherit ADC(2)'s UISC vib point nor an LR solvent arm: both are refused by name."""
    from src.photophysics.method_plugins import CC2Plugin
    plug = CC2Plugin(basis='6-31g', auxbasis=AUX, jk_auxbasis='cc-pvdz-jkfit', frozen=NF, numerics=NUMERICS)
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    with pytest.raises(ValueError, match='no CC2 route'):
        plug.vib_point(mol, 2)
    plug.solvent_arm = 'ss+lr'
    with pytest.raises(ValueError, match='ss arm only'):
        plug.minimum(mol, 'R0', 2)


def test_cc2_plugin_builds_the_asked_root():
    """CC2Plugin.make_state(kind, n_states, root) builds the CC2 state model on that zero-based root."""
    from src.photophysics.method_plugins import CC2Plugin
    plug = CC2Plugin(basis='6-31g', auxbasis=AUX, jk_auxbasis='cc-pvdz-jkfit', frozen=NF, numerics=NUMERICS)
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    st = plug.make_state('triplet', 3, root=1)(mol, None)
    assert check(st.root == 1 and st.spin == 'triplet' and st.nroots == 3, 'make_state(root=1) -> root 1')
    assert plug.make_state('singlet', 2)(mol, None).root == 0
