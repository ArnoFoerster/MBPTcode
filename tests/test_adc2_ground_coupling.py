"""The ADC(2) ground-to-excited derivative coupling d_0n
(gradients.adc.ground_coupling on gradients.ground_coupling).

Checks:

  1. EXACT, in the determinant space: distorted water, STO-3G, DF-RHF on
     def2-universal-jkfit, ADC(2) on cc-pvdz-ri, no frozen core. The exact
     ISR of tests/exact_isr_pp_oracle, built on the code's own density-fitted
     Hamiltonian (h1 chosen so that h1 + G^RI[D_HF] = diag(eps), the
     partitioning the folded ADC(2) uses), gives the truncated overlap
     O(R) = <Psi_0(R0)|Psi_n(R)> (ground row: singles through second order,
     doubles through first) between determinants of the two geometries'
     orbitals. Along a fixed direction its central difference (Richardson
     over h = 2e-3, 1e-3 Bohr) equals the analytic d_0n . u to 1e-7 relative
     for the A' singlet (measured 1e-9), where both terms are live, and for
     S1 (A'', where the amplitude term vanishes by the mirror plane every
     geometry of a triatomic keeps). Leaving the amplitude term out misses the
     A' coupling by more than 5 percent (measured 10).
  2. With a frozen core (formaldehyde, twisted, cc-pVDZ, 1s cores frozen),
     d_0n . u equals the central difference of the linearized overlap
     g(R) = sum_pq gamma^0n_pq(R0) <phi_p(R0)|phi_q(R)> - f(R), f the
     pseudo-energy u1 . t1_2 + u2 . t2 / 2 of the R0 state on the displaced
     geometry's canonical orbitals (signs aligned), to 1e-6 relative: the two
     terms in the canonical gauge, whose sum the symmetric gauge of the code
     must reproduce.
  3. dense = tiled (occupied tiles of a few rows) to 1e-12, S1 and S2.
  4. refusals: a triplet, an SCS-ADC(2) spectrum, a spectrum with no
     correlation fit named.
  4b. on two simulated ranks (the tiled route a fold over ranks takes) every
     rank returns the same bits, the serial tiled route's to 1e-10 (the
     spectrum solved over the ranks again, on an SCF converged to an orbital
     gradient of 1e-12, as test_adc2_spin_vibronic's two-rank test).
  5. internal conversion through the rate table: an ADC(2) `StateMinimum`
     from `from_adc2_spectrum` carries d_ground at its S1 geometry, and
     `tadf_rate_table` computes k_ic from it (NH3, 6-31G, R0 the DF-MP2
     minimum, S1 and T1 small displacements: the Franck-Condon guard holds),
     accepting 'd_ground' (nor the T2 channel's derivative
     soc_dv_up_cart, which `from_adc2_spectrum` now carries); k_ic scales as
     |d_ground|^2.

Run: python -m pytest tests/test_adc2_ground_coupling.py
"""
from dataclasses import replace

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerics.numerics import Numerics
from src.Base.pyscf.pyscf_interface import get_antisymmetrized_spin_integrals
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.gradients import df_correlation_force as dcf
from src.gradients.adc import ground_coupling as agc
from src.gradients.adc.ee_spectrum import adc2_spectrum
from src.gradients.state_models import HFState, MP2State
from src.SingleReference.ADC.eeADC import ee_ri_tiles as _rd
from src.photophysics.minimum import GroundModes, from_adc2_spectrum
from src.photophysics.rate_models import tadf_rate_table
from src.properties.vibronic import normal_modes
from tests import exact_isr_pp_oracle as ox

TIGHT = Numerics(adc={'conv_tol': 1e-12, 'residual_tol': 1e-11})
STEPS = (2e-3, 1e-3)

# --------------------------------------------------------------- oracle
WATER = 'O 0 0 0; H 0.05 0.78 0.55; H -0.04 -0.74 0.61'
ORACLE = ('sto-3g', 'def2-universal-jkfit', 'cc-pvdz-ri')


def scf_of(jk):
    def make(m):
        mf = scf.RHF(m).density_fit(auxbasis=jk)
        mf.conv_tol, mf.conv_tol_grad, mf.verbose, mf.max_cycle = 1e-14, 1e-11, 0, 200
        return mf
    return make


def spectrum_of(mol, basis_set, frozen=0, n=4, spin_scaling=None, aux=True):
    _, jk, ri = basis_set
    mp2 = MP2State(HFState(mol, scf_of(jk)), frozen=frozen,
                   auxbasis=ri if aux else None, numerics=TIGHT,
                   spin_scaling=spin_scaling)
    return adc2_spectrum(mp2, n)


def displaced(mol, u, h):
    m = mol.copy()
    m.set_geom_(mol.atom_coords() + h * u, unit='Bohr')
    m.build(False, False)
    return m


def direction(natm, seed=7):
    u = np.random.default_rng(seed).normal(size=(natm, 3))
    u -= u.mean(axis=0)
    return u / np.linalg.norm(u)


def richardson(f):
    return (4.0 * f[STEPS[1]] - f[STEPS[0]]) / 3.0


def aligned(mol0, mf0, mol, mf):
    """The MO overlap <phi_p(R0)|phi_q(R)>, mf's orbitals sign-flipped in
    place so that its diagonal is positive."""
    M = mf0.mo_coeff.T @ gto.intor_cross('int1e_ovlp', mol0, mol) @ mf.mo_coeff
    s = np.sign(np.diag(M))
    mf.mo_coeff = mf.mo_coeff * s[None, :]
    return M * s[None, :]


def df_system(mol, mf):
    """(eps, h1, g, nocc) in spin orbitals of the density-fitted Hamiltonian
    of `mf` (module docstring, check 1)."""
    B = dcf.RIFactors(mol, mf, ORACLE[2]).B
    nmo = B.shape[0]
    eri = np.einsum('pqP,rsP->pqrs', B, B, optimize=True)
    _, g = get_antisymmetrized_spin_integrals(np.zeros((nmo, nmo)), eri)
    eps = np.repeat(np.asarray(mf.mo_energy, float), 2)
    occ = np.arange(mol.nelectron)
    h1 = np.diag(eps) - np.einsum('piqi->pq', g[:, occ][:, :, :, occ])
    return eps, h1, g, mol.nelectron


def strings(basis):
    """(alpha occupations, beta occupations, sign) of every determinant:
    the interleaved spin orbitals 2p (alpha), 2p+1 (beta) reordered alpha
    first."""
    out = []
    for d in basis.dets:
        occ = [p for p in range(basis.norb) if d >> p & 1]
        sign = (-1) ** sum(1 for i, p in enumerate(occ) for q in occ[i + 1:]
                           if p % 2 == 1 and q % 2 == 0)
        out.append((tuple(p // 2 for p in occ if p % 2 == 0),
                    tuple(p // 2 for p in occ if p % 2 == 1), sign))
    return out


def det_overlap(basis, M):
    """<D(R0)|D'(R)> of every pair of determinants, from the spatial MO
    overlap M (alpha and beta strings factor)."""
    st = strings(basis)
    cache = {}

    def so(a, b):
        if (a, b) not in cache:
            cache[a, b] = np.linalg.det(M[np.ix_(a, b)]) if a else 1.0
        return cache[a, b]
    n = len(st)
    O = np.zeros((n, n))
    for i, (ai, bi, si) in enumerate(st):
        for j, (aj, bj, sj) in enumerate(st):
            if len(ai) == len(aj):
                O[i, j] = si * sj * so(ai, aj) * so(bi, bj)
    return O


def truncated_overlap(g0, rs, rd, O):
    """sum over the ground row's orders of <g_a|O|psi_b>."""
    return (sum(g0[a] @ O @ rs[b] for a in range(3) for b in range(3 - a))
            + sum(g0[a] @ O @ rd[b] for a in range(2) for b in range(2 - a)))


@pytest.fixture(scope='module')
def oracle_case():
    mol0 = gto.M(atom=WATER, basis=ORACLE[0], verbose=0)
    spec = spectrum_of(mol0, ORACLE)
    mf0 = spec.mf
    orc0 = ox.ExactPPISR(None, system=df_system(mol0, mf0))
    w, V = np.linalg.eigh(orc0.truncated_secular())
    u = direction(mol0.natm)
    return mol0, spec, orc0, w, V, u


def oracle_fd(oracle_case, keys):
    """{key: (fd of O, fd of the orbital term alone, oracle root, sign)}."""
    mol0, spec, orc0, w, V, u = oracle_case
    g0 = [x[:, 0] for x in orc0.psi0]
    roots, signs = {}, {}
    for key in keys:
        r = int(np.argmin(np.abs(w - spec.omega['singlet'][key[1]])))
        assert abs(w[r] - spec.omega['singlet'][key[1]]) < 1e-9
        G = orc0.ground_transition_density(V[:, r])
        gs = G[0::2, 0::2] + G[1::2, 1::2]
        gc = spec.transition_density(('ground', 0), key)[0]
        signs[key] = float(np.sign(np.sum(gs * gc)))
        assert np.abs(signs[key] * gs - gc).max() < 1e-9
        roots[key] = (r, G)
    fd = {k: {} for k in keys}
    for h in STEPS:
        side = {}
        for sgn in (1.0, -1.0):
            mol = displaced(mol0, u, sgn * h)
            mf = scf_of(ORACLE[1])(mol)
            mf.kernel()
            M = aligned(mol0, spec.mf, mol, mf)
            orc = ox.ExactPPISR(None, system=df_system(mol, mf))
            O = det_overlap(orc0.basis, M)
            Mso = np.zeros((2 * len(M), 2 * len(M)))
            Mso[0::2, 0::2] = Mso[1::2, 1::2] = M
            for key, (r, G) in roots.items():
                rs, rd = orc._parts(V[:, r])
                side[key, sgn] = (truncated_overlap(g0, rs, rd, O), float(np.sum(G * Mso)))
        for key in keys:
            fd[key][h] = [(a - b) / (2.0 * h) for a, b in zip(side[key, 1.0], side[key, -1.0])]
    out = {}
    for key in keys:
        tot = richardson({h: fd[key][h][0] for h in STEPS})
        orb = richardson({h: fd[key][h][1] for h in STEPS})
        out[key] = (signs[key] * tot, signs[key] * orb)
    return out


def test_exact_isr_overlap(oracle_case):
    mol0, spec, _, _, _, u = oracle_case
    s1, s3 = ('singlet', 0), ('singlet', 2)
    ref = oracle_fd(oracle_case, (s1, s3))
    for key in (s1, s3):
        d, info = agc.adc2_ground_coupling(spec, key, route='dense')
        analytic = float(np.sum(u * d))
        tot, orb = ref[key]
        assert abs(analytic - tot) < 1e-7 * abs(tot), (key, analytic, tot)
        assert abs(tot) > 1e-2
    # the A' state: the amplitude term matters
    tot, orb = ref[s3]
    assert abs(orb - tot) > 0.05 * abs(tot)


# ------------------------------------------------- frozen core, tiles
H2CO = 'C 0 0 0.0; O 0.05 -0.03 1.25; H 0.12 0.943 -0.588; H -0.20 -0.943 -0.588'
H2CO_SET = ('cc-pvdz', 'cc-pvdz-jkfit', 'cc-pvdz-ri')


@pytest.fixture(scope='module')
def h2co():
    mol = gto.M(atom=H2CO, basis=H2CO_SET[0], verbose=0)
    return mol, spectrum_of(mol, H2CO_SET, frozen=2, n=3)


def test_frozen_core_linearized_overlap(h2co):
    mol0, spec = h2co
    key = ('singlet', 0)
    op, y, omega, t1 = spec.root(key)
    y = y / np.linalg.norm(y)
    x = np.sqrt(t1 / 2.0) * y.reshape(op.no, op.nv)
    Z, _ = _rd.root_doubles(op, y, omega, t1)
    gamma = spec.transition_density(('ground', 0), key)[0]
    nocc = mol0.nelectron // 2
    u = direction(mol0.natm)
    fd = {}
    for h in STEPS:
        side = []
        for sgn in (1.0, -1.0):
            mol = displaced(mol0, u, sgn * h)
            mf = scf_of(H2CO_SET[1])(mol)
            mf.kernel()
            M = aligned(mol0, spec.mf, mol, mf)
            B = dcf.RIFactors(mol, mf, H2CO_SET[2], TIGHT).B
            f = agc.dense_pieces(B, mf.mo_energy, 2, nocc, x, Z)[0]
            side.append(float(np.sum(gamma * M)) - f)
        fd[h] = (side[0] - side[1]) / (2.0 * h)
    ref = richardson(fd)
    d, _ = agc.adc2_ground_coupling(spec, key, route='dense')
    analytic = float(np.sum(u * d))
    assert abs(analytic - ref) < 1e-6 * abs(ref), (analytic, ref)


def test_dense_and_tiled_agree(h2co):
    _, spec = h2co
    numerics = spec.numerics
    for key in (('singlet', 0), ('singlet', 1)):
        dense, i_d = agc.adc2_ground_coupling(spec, key, route='dense')
        spec.numerics = TIGHT.derive('tiles of two occupied rows', layout={'tile_gb': 2e-4})
        try:
            tiled, i_t = agc.adc2_ground_coupling(spec, key, route='tiled')
        finally:
            spec.numerics = numerics
        assert np.abs(dense - tiled).max() < 1e-12, key
        assert abs(i_d['value'] - i_t['value']) < 1e-13
        assert np.abs(dense).max() > 1e-2


def test_refusals(h2co):
    mol, spec = h2co
    with pytest.raises(ValueError, match='singlet'):
        agc.adc2_ground_coupling(spec, ('triplet', 0))
    scs = spectrum_of(mol, H2CO_SET, frozen=2, n=1, spin_scaling='scs')
    with pytest.raises(ValueError, match='plain ADC'):
        agc.adc2_ground_coupling(scs, ('singlet', 0))
    bare = spectrum_of(mol, H2CO_SET, frozen=2, n=1, aux=False)
    with pytest.raises(ValueError, match='correlation fit'):
        agc.adc2_ground_coupling(bare, ('singlet', 0))


def test_two_ranks(h2co):
    mol, _ = h2co

    def tight(m):
        mf = scf_of(H2CO_SET[1])(m)
        mf.conv_tol_grad = 1e-12
        return mf

    def spec():
        mp2 = MP2State(HFState(mol, tight), frozen=2, auxbasis=H2CO_SET[2], numerics=TIGHT)
        return adc2_spectrum(mp2, 2)
    key = ('singlet', 0)
    serial = agc.adc2_ground_coupling(spec(), key, route='tiled')[0]
    outs = run_simulated(lambda comm: agc.adc2_ground_coupling(spec(), key)[0], 2)
    assert np.array_equal(outs[0], outs[1])
    assert np.abs(outs[0] - serial).max() < 1e-10 * max(1.0, np.abs(serial).max())


# ------------------------------------------------------ the rate table
#: the DF-MP2/6-31G minimum of NH3 (frozen 1s, cc-pvdz-jkfit / cc-pvdz-ri), Bohr
NH3_R0 = np.array([[0.0, 0.002243, 0.024422],
                   [0.0, 1.849993, -0.454591],
                   [1.602829, -0.926130, -0.436771],
                   [-1.602829, -0.926130, -0.436772]])
NH3_SET = ('6-31g', 'cc-pvdz-jkfit', 'cc-pvdz-ri')
SOC = Numerics().derive('an operator without the X2C decoupling noise',
                        properties={'soc_one_electron': 'breit-pauli',
                                    'soc_two_electron': 'somf'})


def nh3(X):
    return gto.M(atom=[(s, x) for s, x in zip('NHHH', X)], basis=NH3_SET[0], unit='Bohr',
                 verbose=0)


def test_internal_conversion_through_the_rate_table():
    umbrella = np.zeros_like(NH3_R0)
    umbrella[0, 2] = 1.0
    umbrella[1:, 2] = -14.007 / (3 * 1.008)
    umbrella /= np.linalg.norm(umbrella)
    stretch = NH3_R0 - NH3_R0[0]
    stretch[0] = 0.0
    stretch /= np.linalg.norm(stretch)
    at = {'R0': NH3_R0, 'S1': NH3_R0 + 0.06 * umbrella + 0.02 * stretch,
          'T1': NH3_R0 + 0.05 * umbrella + 0.015 * stretch}
    # one N-H longer than the others: under C3v T2 is one of a degenerate
    # pair, whose spin-orbit element has no derivative of its own
    bond = NH3_R0[1] - NH3_R0[0]
    for where in ('S1', 'T1'):
        at[where] = at[where].copy()
        at[where][1] += 0.05 * bond / np.linalg.norm(bond)
    mins = {}
    for where, X in at.items():
        spec = spectrum_of(nh3(X), NH3_SET, frozen=1, n=3)
        mins[where] = from_adc2_spectrum(spec, where, 3, numerics=SOC)
    mol0 = nh3(NH3_R0)
    mf = scf.RHF(mol0).run(conv_tol=1e-11, verbose=0)
    omega, modes, masses, _ = normal_modes(None, mol0, hess=mf.Hessian().kernel())
    gm = GroundModes(omega, modes, masses, 'analytic')
    s1 = mins['S1']
    assert s1.d_ground is not None and np.abs(s1.d_ground).max() > 1e-3
    assert 'analytic ADC(2)' in s1.provenance['d_ground']
    table = tadf_rate_table(gm, mins['R0'], s1, mins['T1'], mol0, 300.0, 0.05, 'stacked')
    # d_ground and the T2 channel's derivative are the minimum's own now
    assert not ({'d_ground', 'soc_dv_up_cart', 'soc_dv_cart'}
                & set(table['channels_refused'].get('S1', ())))
    assert s1.soc_dv_up_cart.shape == (mol0.natm, 3, 3)
    assert table['ic_fc_lambda']['status'] == 'computed', table['ic_fc_lambda']
    k = table['k_ic']
    assert k is not None and np.isfinite(k) and k > 0.0
    twice = tadf_rate_table(gm, mins['R0'], replace(s1, d_ground=2.0 * s1.d_ground),
                            mins['T1'], mol0, 300.0, 0.05, 'stacked')
    assert twice['k_ic'] == pytest.approx(4.0 * k, rel=1e-12)
    # ADC(2) fills F_n0 = -F_0n; without it (an old record) the same bits
    assert np.array_equal(s1.d_ground_reverse, -s1.d_ground)
    bare = tadf_rate_table(gm, mins['R0'], replace(s1, d_ground_reverse=None), mins['T1'],
                           mol0, 300.0, 0.05, 'stacked')
    assert bare['k_ic'] == k
