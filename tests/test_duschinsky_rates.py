"""The Duschinsky block beside the rate table (`photophysics.duschinsky_rates`),
on synthetic Hessians written as ORCA .hess files (no electronic structure).

Pinned here:
  - with one Hessian for S0 and S1 (no rotation, no frequency change) the
    block's k_IC is the rate table's own, which expands both states in the S0
    modes (relative 1e-6: the two time integrals differ);
  - ISC and RISC come from `rate_chain` on the declared S1 and T1 Hessians,
    labelled, with every file's path and sha256; T1's zero-point energy is
    flagged ('tddft_t1_zero_point'), always;
  - one soft imaginary mode is taken at its modulus, the other modes
    unchanged, and flagged ('hessian_soft_imaginary_abs'); two, or one
    beyond HESSIAN_SOFT_IMAGINARY_MAX_CM, refuse the file;
  - a file changed after it was declared is refused;
  - an undefined spin-orbit derivative makes its crossing Condon only here
    too, named;
  - the case itself: every pair of its Hessians has a curvilinear J whose
    singular values stand a tenth of the bar inside the guard's
    [DUSCHINSKY_CURVILINEAR_SV_MIN, 1 / DUSCHINSKY_CURVILINEAR_SV_MIN], on the
    mode basis `tests.test_rate_chain.vibrations` builds the same on every
    LAPACK, so the block computes everywhere.
"""
import warnings
from dataclasses import replace

import numpy as np
import pytest
from pyscf import gto

from src.Base.geometry.geometry import molecule_at
from src.Base.numerics.constants import (DUSCHINSKY_CURVILINEAR_SV_MIN,
                                         HARTREE_TO_CM, HARTREE_TO_EV,
                                         HESSIAN_SOFT_IMAGINARY_MAX_CM)
from src.photophysics import duschinsky_rates, rate_models
from src.photophysics.minimum import GroundModes, StateMinimum
from src.photophysics.rate_models import RateRefused
from src.properties.duschinsky import (CartesianHessian, duschinsky_model,
                                       mode_sets)
from src.properties.vibronic import normal_modes
from tests.test_rate_chain import GEO, hessian, vibrations

CM = 1.0 / HARTREE_TO_CM
T = 300.0
LAMBDA_ENV_EV = 0.05
W_S0 = np.array([1000., 1200., 1300., 1550., 2950., 3050.]) * CM
W_S1 = np.array([900., 1100., 1250., 1450., 2900., 3000.]) * CM
W_T1 = np.array([950., 1150., 1250., 1500., 2900., 3020.]) * CM


@pytest.fixture(scope='module')
def mol():
    return gto.M(atom=GEO, basis='sto-3g', verbose=0)


def hessian_of(mol, omega2, source):
    """A Cartesian Hessian at `mol` whose mass-weighted eigenvalues on the
    vibrational space are `omega2` (negative: an imaginary mode)."""
    masses, v = vibrations(mol)
    s = np.repeat(masses, 3) ** 0.5
    hm = v @ np.diag(omega2) @ v.T
    return CartesianHessian(mol, hm * s[:, None] * s[None, :], source)


def write_hess(path, hess):
    """`hess` as an ORCA .hess file."""
    h = np.asarray(hess.hessian, float).reshape(3 * hess.mol.natm, -1)
    n = h.shape[0]
    lines = ['', '$orca_hessian_file', '', '$hessian', str(n)]
    for c0 in range(0, n, 5):
        cols = list(range(c0, min(c0 + 5, n)))
        lines.append('      ' + ' '.join(f'{c:18d}' for c in cols))
        for r in range(n):
            lines.append(f'{r:6d} ' + ' '.join(f'{h[r, c]:.15e}'
                                               for c in cols))
    lines += ['', '$atoms', str(hess.mol.natm)]
    for i, (x, y, z) in enumerate(hess.mol.atom_coords()):
        lines.append(f' {hess.mol.atom_pure_symbol(i)}  1.0  {x:.15f} '
                     f'{y:.15f} {z:.15f}')
    lines += ['', '$end', '']
    path.write_text('\n'.join(lines))
    return path


def moved(mol, dq):
    """`mol` moved by the mass-weighted displacement dq on the S0 modes.

    The S0 Hessian's modes are the columns of `vibrations(mol)` in the order
    of W_S0 (ascending), so the displacement is taken on that basis, whose
    signs are fixed, and not on the modes an eigensolver returns for the
    Hessian: their signs are the library's, and with them which side of R0
    each minimum lands on (OpenBLAS on Linux put S1 and T1 where the
    curvilinear J of the pair leaves the guard)."""
    masses, v = vibrations(mol)
    dx = (v @ dq) * np.repeat(masses, 3) ** -0.5
    return molecule_at(mol, mol.atom_coords() + dx.reshape(-1, 3))


def minimum(where, coords, e0, energy, socme, dv, d_ground):
    return StateMinimum(
        method='gw-bse', where=where, coords_bohr=np.asarray(coords),
        e0=e0, energy=energy, omega={k: v - e0 for k, v in energy.items()},
        emitter='S1', reservoir='T1', socme=np.asarray(socme, float),
        soc_dv_cart=None if dv is None else np.asarray(dv, float),
        soc_dv_paths=None if dv is None else {'triplet2': np.asarray(dv)},
        dipole=np.eye(3), f_osc=np.array([0.1, 0.05, 0.01]),
        d_ground=np.asarray(d_ground, float), solvation='gas')


SOCME = np.array([[0.4, 0.3, 0.2], [0.3, 6.0, 0.2], [0.2, 0.1, 0.1],
                  [0.1, 0.1, 0.1]]) / HARTREE_TO_CM


def case(tmp_path, mol, same_s0_s1=False):
    """(declared Hessians, R0, S1 and T1 minima, the S0 modes): S1 and T1
    displaced from R0 along the S0 modes, every energy consistent with the
    displacements (the guards pass). `same_s0_s1`: the S1 Hessian is the
    S0 one, at R0 (no rotation, no frequency change)."""
    h0 = hessian(mol, W_S0, None, 'S0')
    # on the fixed basis of `vibrations` (`moved`): the displacement the
    # pinned stack's eigensolver applied, where every pair stands inside the
    # curvilinear guard (`test_the_case_stands_inside_the_curvilinear_guard`)
    dq_s = np.array([-4.0, -3.0, 2.0, 1.0, 0.5, 0.3]) * 3.0
    # T1 on the other side of R0: S1 and T1 well apart, so the S1 <-> T1
    # reorganization stands above the frequency change's band moment
    dq_t = -0.5 * dq_s
    mol_s = moved(mol, dq_s)
    mol_t = moved(mol, dq_t)
    h1 = (hessian(mol, W_S0, None, 'S1') if same_s0_s1 else
          hessian(mol_s, W_S1, None, 'S1', like=mol))
    h3 = hessian(mol_t, W_T1, None, 'T1', like=mol)
    files = [write_hess(tmp_path / f'{k}.hess', h)
             for k, h in (('s0', h0), ('s1', h1), ('t1', h3))]
    lam0 = 0.5 * float(np.sum((W_S0 * dq_s) ** 2))   # E_S0(R_S1) - E_S0(R0)
    lam_t = 0.5 * float(np.sum((W_S0 * (dq_s - dq_t)) ** 2))
    # small gaps: the real-time Duschinsky density resolves them
    e0, gap_s, gap_t = -114.0, 0.02, 0.015
    rng = np.random.default_rng(3)
    d_ground = 0.2 * rng.standard_normal((mol.natm, 3))
    dv = 2e-7 * rng.standard_normal((mol.natm, 3, 3))
    vert = minimum('R0', mol.atom_coords(), e0,
                   {'S1': e0 + gap_s + lam0, 'T1': e0 + gap_t + 0.01},
                   SOCME, dv, d_ground)
    e_s1, e_t1 = e0 + lam0 + gap_s, e0 + gap_t + 0.002
    s1 = minimum('S1', mol_s.atom_coords(), e0 + lam0,
                 {'S1': e_s1, 'T1': e_t1 + lam_t, 'S2': e_s1 + 0.02,
                  'T2': e_t1 + lam_t + 0.005}, SOCME, dv, d_ground)
    t1 = minimum('T1', mol_t.atom_coords(), e0 + 0.25 * lam0,
                 {'S1': e_s1 + lam_t, 'T1': e_t1, 'S2': e_s1 + lam_t + 0.02,
                  'T2': e_t1 + 0.005}, SOCME, dv, d_ground)
    omega, modes, masses, _ = normal_modes(None, mol=mol, hess=h0.hessian)
    return (duschinsky_rates.ExcitedHessians.of(
                *files, grids=('DEFGRID2', 'grid7', 'grid7')), vert, s1, t1,
            GroundModes(omega, modes, masses, 'df'))


def test_the_case_stands_inside_the_curvilinear_guard(tmp_path, mol):
    hessians, *_ = case(tmp_path, mol)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        held = hessians.read(mol, [])
    bar = 1.1 * DUSCHINSKY_CURVILINEAR_SV_MIN
    for a, b in (('S0', 'S1'), ('S0', 'T1'), ('S1', 'T1')):
        model = duschinsky_model(held[a], held[b], 'curvilinear')
        s = np.linalg.svd(model.J, compute_uv=False)
        assert bar < s.min() and s.max() < 1.0 / bar, (a, b, s)


def test_one_hessian_for_s0_and_s1_gives_the_tables_k_ic(tmp_path, mol):
    hessians, vert, s1, t1, modes = case(tmp_path, mol, same_s0_s1=True)
    warnings.simplefilter('ignore')
    table = rate_models.tadf_rate_table(modes, vert, s1, t1, mol, T,
                                        LAMBDA_ENV_EV, 'stacked')
    assert table['ic_fc_lambda']['status'] == 'computed'
    block = duschinsky_rates.duschinsky_alongside(
        hessians, vert, s1, t1, mol, T, LAMBDA_ENV_EV, 'stacked')
    ic = block['internal_conversion']
    assert ic['duschinsky_guard']['status'] == 'computed', ic
    assert ic['zero_point_shift_eV'] == pytest.approx(0.0, abs=1e-12)
    assert 'fc_density_at_roundoff' not in block['numerical_flags']
    assert block['k_ic'] == pytest.approx(table['k_ic'], rel=1e-6)


def test_the_block_is_labelled_hashed_and_flags_t1(tmp_path, mol):
    hessians, vert, s1, t1, _ = case(tmp_path, mol)
    with pytest.warns(duschinsky_rates.TddftZeroPoint):
        block = duschinsky_rates.duschinsky_alongside(
            hessians, vert, s1, t1, mol, T, LAMBDA_ENV_EV, 'stacked')
    assert block['label'] == duschinsky_rates.LABEL
    for state, name in (('S0', 's0'), ('S1', 's1'), ('T1', 't1')):
        assert block['hessians']['paths'][state].endswith(f'{name}.hess')
        assert len(block['hessians']['sha256'][state]) == 64
    assert 'tddft_t1_zero_point' in block['numerical_flags']
    assert 'DMABN' in block['numerical_flags']['tddft_t1_zero_point']
    assert 'duschinsky_mixed_grids' in block['numerical_flags']
    assert block['hessians']['grids'] == {'S0': 'DEFGRID2', 'S1': 'grid7',
                                          'T1': 'grid7'}
    assert block['channel_models'] is duschinsky_rates.CHANNEL_MODELS
    assert 'meV' in block['numerical_flags']['tddft_t1_zero_point']
    chain = block['isc_risc']
    assert 'refused' not in chain, chain.get('refused')
    assert block['k_isc'] == chain['ISC']['k_eff'] > 0.0
    assert block['k_risc'] == chain['RISC']['k_eff'] > 0.0
    assert chain['ISC']['k_ht'] > 0.0
    assert block['k_ic'] > 0.0
    assert len(block['internal_conversion']['k_ic_modes']) == 3


def test_a_soft_imaginary_mode_is_taken_at_its_modulus(mol):
    soft = 30.0 * CM
    omega2 = np.append(W_S0 ** 2, 0.0)[:6].copy()
    omega2[0] = -soft ** 2
    hess = hessian_of(mol, omega2, 'S1')
    flags = []
    with pytest.warns(duschinsky_rates.SoftImaginaryMode, match='30.0'):
        fixed = duschinsky_rates.soft_imaginary_as_real(hess, flags)
    assert flags == ['hessian_soft_imaginary_abs']
    omega = normal_modes(None, mol=mol, hess=fixed.hessian)[0]
    want = np.sort(np.abs(np.sqrt(np.abs(omega2))))
    assert np.allclose(np.sort(omega), want, rtol=1e-9, atol=1e-12)
    clean = hessian_of(mol, W_S0 ** 2, 'S0')
    assert duschinsky_rates.soft_imaginary_as_real(clean, []) is clean


@pytest.mark.parametrize('imaginary_cm', [
    (HESSIAN_SOFT_IMAGINARY_MAX_CM + 10.0,), (20.0, 25.0)])
def test_two_or_a_large_imaginary_mode_refuse_the_file(mol, imaginary_cm):
    omega2 = (W_S0 ** 2).copy()
    for k, cm in enumerate(imaginary_cm):
        omega2[k] = -(cm * CM) ** 2
    with pytest.raises(RateRefused, match='not a minimum'):
        duschinsky_rates.soft_imaginary_as_real(
            hessian_of(mol, omega2, 'T1'), [])


def test_a_file_changed_after_it_was_declared_is_refused(tmp_path, mol):
    hessians, *_ = case(tmp_path, mol)
    path = tmp_path / 't1.hess'
    path.write_text(path.read_text() + '\n')
    with pytest.raises(RateRefused, match='not the T1 Hessian declared'):
        hessians.read(mol, [])


def test_an_undefined_derivative_is_condon_only_here_too(tmp_path, mol):
    hessians, vert, s1, t1, _ = case(tmp_path, mol)
    nan = np.full((mol.natm, 3, 3), np.nan)
    t1 = replace(t1, soc_dv_cart=nan, soc_dv_paths={'triplet2': nan})
    warnings.simplefilter('ignore')
    block = duschinsky_rates.duschinsky_alongside(
        hessians, vert, s1, t1, mol, T, LAMBDA_ENV_EV, 'stacked')
    assert set(block['ht_withheld']) == {'RISC T1->S1'}
    assert block['isc_risc']['RISC']['k_ht'] == 0.0
    assert block['isc_risc']['ISC']['k_ht'] > 0.0
    assert 'coupling_gap_undefined' in block['numerical_flags']


def test_the_t2_pairs_take_their_herzberg_teller_term(tmp_path, mol):
    hessians, vert, s1, t1, _ = case(tmp_path, mol)
    rng = np.random.default_rng(5)
    up = {m.where: replace(m, soc_dv_up_cart=2e-7 * rng.standard_normal(
        (mol.natm, 3, 3)), soc_dv_up_paths={}) for m in (s1, t1)}
    warnings.simplefilter('ignore')
    plain = duschinsky_rates.duschinsky_alongside(
        hessians, vert, s1, t1, mol, T, LAMBDA_ENV_EV, 'stacked')
    got = duschinsky_rates.duschinsky_alongside(
        hessians, vert, up['S1'], up['T1'], mol, T, LAMBDA_ENV_EV, 'stacked')
    for name, pair in (('ISC', 'S1->T2'), ('RISC', 'T2->S1')):
        assert plain['isc_risc'][name]['up_herzberg_teller'] is None
        rec = got['isc_risc'][name]['up_herzberg_teller']
        assert rec['pair'] == pair and rec['dv_dq_rms_cm'] > 0.0
        before = {p['pair']: p for p in
                  plain['isc_risc'][name]['manifold']['pairs']}
        after = {p['pair']: p for p in
                 got['isc_risc'][name]['manifold']['pairs']}
        # T2 lies within the thermal window of both minima
        assert after[pair]['herzberg_teller']
        assert after[pair]['k'] > before[pair]['k']
        # the reference pair is untouched
        assert got['isc_risc'][name]['k_pair'] == plain['isc_risc'][name][
            'k_pair']
