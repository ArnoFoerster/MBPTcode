"""The space response of multilevel CC3 forces (gradients.cc3.mlcc3_space_response): forces with the spaces
re-selected at every geometry (natural orbitals of the shared CC2 ground + S1 + T1 density, counts fixed).

The FD reference re-selects at every stencil point with the PRODUCTION solvers (CC2 ground state and roots for the
density, mlcc.multilevel.MLCC3 for the energy), all converged to 1e-11. Before an FD derivative is compared, the
selection detector must report no change on the whole stencil: the counts that the reference's midway cuts give are
the reference counts, the carried and the re-selected kept spaces overlap with smallest singular value above
MLCC3_SELECTION_OVERLAP_MIN, and the gap ratios move by less than GAP_DRIFT. If the stencil is not clean, h is halved,
from FD_STEP down to FD_FLOOR. Molecules as tests/test_cc3_gradient.py: water 6-31G, one frozen core, counts
k_S 6 / k_T 4 (gap ratios 0.24 / 0.52); formaldehyde twisted, cc-pVDZ, two frozen cores, k_S 20 / k_T 13 (0.15 / 0.14).
Checks:

  1. water: the S0, S1 and T1 forces F_b against five-point central differences of the re-selected energy on four
     coordinates, to 1e-8 Ha/Bohr. On the same stencil, F_b - F_a equals the FD of Phi = sum lambda D^V_pq in the
     carried natural-orbital frame to 1e-9. The orbital gradient inside a group vanishes to 1e-9 (in-group
     invariance);
  2. the small-gap flag fires on a cut between nearly equal occupations;
  3. formaldehyde (slow): S0, S1 and T1 as in 1;
  4. a cut forced into a small gap (formaldehyde S0, k_S 13 / k_T 5, triples gap ratio 0.013, slow): the flag fires
     and F_b equals the FD of the re-selected energy at the smallest step of SMALL_GAP_STEPS whose stencil keeps the
     selection, to 1e-8 Ha/Bohr (the function is smooth but steep there: at h = 1e-3 the five-point truncation error
     is about 2e-8);
  5. the gap-seeking counts and the force numerics: the rule moves the threshold's count to the largest gap ratio
     in its window, and a force tightens the CC2 vector tolerances of default numerics (energies keep theirs).

Every force prints |F_b - F_a|, max |lambda|, the gap ratios and the smallest sigma_min over its stencils.

Run: python -m pytest tests/test_mlcc3_space_response.py
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.Base.numerics.numerics import Numerics
from src.SingleReference.CC.mlcc.multilevel import MLCC3
from src.gradients.cc3 import mlcc3_space_response as sr
from src.gradients.cc3.cc3_gradient import CC3Reference
from src.gradients.cc3.mlcc3_gradient import MLCC3Reference
from tests.adc_common import AUX, NF
from tests.test_cc3_gradient import FORCE_TOL, H2CO_COORDS, KINDS, NF_H2CO, WATER_COORDS, h2co, water

FD_STEP, FD_FLOOR = 1e-3, 1e-4
PHI_TOL = 1e-9
INSIDE_TOL = 1e-9
# the largest relative change of a gap ratio over a stencil
GAP_DRIFT = 0.1
# the production CC2 roots enter the selection density: their vectors converged as tightly as the energies
NUMERICS = Numerics(cc3={'ground_conv_tol': 1e-11, 'root_residual_tol': 1e-11, 'cc2_root_residual': 1e-11,
                         'cc2_residual_tol': 1e-11, 'omega_tol': 1e-12})
WATER_COUNTS = (6, 4)
H2CO_COUNTS = (20, 13)
# a triples cut in a small occupation gap (ratio 0.013) and its steps, two coordinates
SMALL_GAP_COUNTS = (13, 5)
SMALL_GAP_STEPS = (1e-3, 5e-4, 2.5e-4)
SMALL_GAP_COORDS = ((0, 2), (2, 1))


def at_counts(counts):
    """NUMERICS with the multilevel counts held fixed at (k_S, k_T)."""
    return NUMERICS.derive('multilevel CC3 forces at fixed counts', cc3={'mlcc3_counts': counts})


def reselected(mol, mf, nf, counts, kind, reference, ao_vecs, lam):
    """(E_ML re-selected at fixed counts from the production solvers, Phi in the carried natural-orbital frame, the
    detector's record) at one geometry."""
    numerics = at_counts(counts)
    base = CC3Reference(mol, mf, nf, AUX, numerics)
    sel = sr.select(base)
    det = sr.detect(reference, ao_vecs, mol, mf, sel)
    no = base.no
    ref = MLCC3Reference(mol, mf, nf, AUX, sel.rotation(base.canonical[2], no), (no, counts[0]), (no, counts[1]),
                         numerics)
    d = ref.space('singlet')
    e = mf.e_tot + MLCC3(d).ground()
    if kind is not None:
        ds = ref.space(kind)
        ds.share_ground_state(d)
        e += MLCC3(ds).roots(ref.starts(kind, 1))[0]['omega']
    frame = sr.carried_frame(mol, mf, ao_vecs)
    return e, 0.5 * np.sum(lam * (frame.T @ sel.density @ frame)), det


def clean(dets, reference):
    gaps0 = reference.gap_ratios()
    for det in dets:
        if det['changed']:
            return False
        for name, g in det['gaps'].items():
            if gaps0[name] is not None and abs(g - gaps0[name]) > GAP_DRIFT * gaps0[name]:
                return False
    return True


def fd_gate(build, nf, counts, coords, kind):
    mol, mf = build()
    fb, info = sr.mlcc3_force_b(mol, mf, nf, AUX, spin=kind, numerics=at_counts(counts))
    sel, lam, fa = info['selection'], info['lam'], info['F_a']
    ao_vecs = sr.ao_natural_orbitals(mol, mf, sel)
    label = kind or 'S0'
    print(f'  {label}: |F_b - F_a| {info["dF_max"]:.2e}  max|lambda| {info["lambda_max"]:.2e}  gaps '
          f'{info["gaps"]}  max|W| inside groups {info["W_inside"]:.1e}')
    assert info['W_inside'] < INSIDE_TOL
    errs, phi_errs, sigma = [], [], 1.0
    for a, x in coords:
        h = FD_STEP
        while True:
            pts = {}
            for k in (-2, -1, 1, 2):
                s = np.zeros((mol.natm, 3))
                s[a, x] = k * h
                pts[k] = reselected(*build(s), nf, counts, kind, sel, ao_vecs, lam)
            if clean([p[2] for p in pts.values()], sel) or h / 2 < FD_FLOOR:
                break
            h /= 2
        assert clean([p[2] for p in pts.values()], sel), f'no stencil keeps the selection on ({a}, {x})'
        sigma = min([sigma] + [min(p[2]['sigma_min'].values()) for p in pts.values()])

        def deriv(i):
            return (pts[-2][i] - 8 * pts[-1][i] + 8 * pts[1][i] - pts[2][i]) / (12 * h)
        fd, dphi = deriv(0), deriv(1)
        errs.append(abs(fb[a, x] - fd))
        phi_errs.append(abs(fb[a, x] - fa[a, x] - dphi))
        print(f'  {label} atom {a} axis {x} h {h:.1e}: F_b {fb[a, x]:.12f} FD {fd:.12f} diff {fb[a, x] - fd:.2e} | '
              f'F_b - F_a {fb[a, x] - fa[a, x]:.3e} FD of Phi diff {fb[a, x] - fa[a, x] - dphi:.2e}')
    print(f'  {label}: smallest sigma_min over the stencils {sigma:.8f}')
    return max(errs), max(phi_errs)


@pytest.mark.parametrize('kind', KINDS)
def test_water_reselected_forces_are_finite_differences(kind):
    err, phi_err = fd_gate(water, NF, WATER_COUNTS, WATER_COORDS, kind)
    assert err < FORCE_TOL
    assert phi_err < PHI_TOL


def test_small_gap_flag_fires():
    flags = []
    with warnings.catch_warnings(record=True):
        warnings.simplefilter('always')
        sr.Selection(np.diag([1.0, 0.5, 0.499, 0.1]), 2, 1, flags)
    assert [f['flag'] for f in flags] == ['mlcc3_cut_in_small_gap']
    flags = []
    sr.Selection(np.diag([1.0, 0.5, 0.3, 0.1]), 2, 1, flags)
    assert flags == []


def test_gap_seeking_counts_and_force_numerics():
    n = np.array([1.0, 0.5, 0.45, 0.2, 0.19, 0.05, 0.04])
    # gap ratios (n_k-1 - n_k) / n_k-1 for k = 1..6: 0.5, 0.1, 0.556, 0.05, 0.737, 0.2; the cut 0.2 keeps 3
    assert sr.kept_count(n, 0.2) == 3
    assert sr.gap_seeking_count(n, 0.2, window=1) == 3
    assert sr.gap_seeking_count(n, 0.2, window=2) == 5
    # the triples count on the leading k_S = 5: the cut 0.3 keeps 3, the largest gap ratio of the window 1..4
    assert sr.gap_seeking_counts(n, (0.2, 0.3), window=2) == (5, 3)
    num, changed = sr.force_numerics(Numerics())
    assert num.cc3.cc2_residual_tol <= sr.MLCC3_FORCE_CC2_RESIDUAL_TOL and num.cc3.omega_tol <= sr.MLCC3_FORCE_OMEGA_TOL
    assert set(changed) == {'cc2_residual_tol', 'omega_tol'}
    assert sr.force_numerics(NUMERICS)[1] == {}


@pytest.mark.parametrize('coord', SMALL_GAP_COORDS)
def test_formaldehyde_small_gap_force_matches_finite_differences(coord):
    mol, mf = h2co()
    flags = []
    with warnings.catch_warnings(record=True):
        warnings.simplefilter('always')
        fb, info = sr.mlcc3_force_b(mol, mf, NF_H2CO, AUX, numerics=at_counts(SMALL_GAP_COUNTS),
                                     flags=flags)
    assert 'mlcc3_cut_in_small_gap' in [f['flag'] for f in flags]
    sel, lam = info['selection'], info['lam']
    ao_vecs = sr.ao_natural_orbitals(mol, mf, sel)
    print(f'  small gap: |F_b - F_a| {info["dF_max"]:.2e}  max|lambda| {info["lambda_max"]:.2e}  gaps {info["gaps"]}')
    a, x = coord
    diffs = []
    for h in SMALL_GAP_STEPS:
        pts = {}
        for k in (-2, -1, 1, 2):
            s = np.zeros((mol.natm, 3))
            s[a, x] = k * h
            pts[k] = reselected(*h2co(s), NF_H2CO, SMALL_GAP_COUNTS, None, sel, ao_vecs, lam)
        ok = clean([p[2] for p in pts.values()], sel)
        fd = (pts[-2][0] - 8 * pts[-1][0] + 8 * pts[1][0] - pts[2][0]) / (12 * h)
        sigma = min(min(p[2]['sigma_min'].values()) for p in pts.values())
        print(f'  small gap atom {a} axis {x} h {h:.1e}: F_b {fb[a, x]:.12f} FD {fd:.12f} diff {fb[a, x] - fd:.2e}'
              f' sigma_min {sigma:.8f} stencil {"clean" if ok else "CHANGED"}')
        if ok:
            diffs.append(fb[a, x] - fd)
    # steep but smooth: the difference falls with h (the FD truncation error), and the smallest clean step meets the bar
    assert diffs and abs(diffs[-1]) < FORCE_TOL


@pytest.mark.parametrize('kind', KINDS)
def test_formaldehyde_reselected_forces_are_finite_differences(kind):
    err, phi_err = fd_gate(h2co, NF_H2CO, H2CO_COUNTS, H2CO_COORDS, kind)
    assert err < FORCE_TOL
    assert phi_err < PHI_TOL
