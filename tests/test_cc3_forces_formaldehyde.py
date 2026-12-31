"""CC3 and multilevel CC3 forces on formaldehyde against finite differences: the large cases of
tests/test_cc3_gradient.py, tests/test_mlcc3_gradient.py and tests/test_mlcc3_space_response.py, whose water cases
run in the slow tier.

Formaldehyde twisted and pyramidalized, cc-pVDZ, two frozen cores; five-point differences on four coordinates, to
1e-8 Ha/Bohr. The dense triples arrays take 16 to 24 GB, and one state takes half an hour to an hour at one thread.
Checks:

  1. CC3: the S0, S1 and T1 forces;
  2. multilevel CC3 at fixed spaces (CCSD 6 / 20, triples 6 / 13): S0, S1 and T1;
  3. multilevel CC3 with the spaces re-selected at every geometry (k_S 20 / k_T 13): S0, S1 and T1, and the
     derivative of the selection term to 1e-9;
  4. a cut forced into a small gap (S0, k_S 13 / k_T 5, triples gap ratio 0.013): the flag fires and the force
     equals the difference of the re-selected energy at the smallest step whose stencil keeps the selection (the
     function is smooth but steep there: at h = 1e-3 the five-point truncation error is about 2e-8).

Run: python -m pytest tests/test_cc3_forces_formaldehyde.py
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto, scf

from src.gradients.cc3 import mlcc3_space_response as sr
from tests import test_cc3_gradient, test_mlcc3_gradient, test_mlcc3_space_response
from tests.adc_common import AUX, JKFIT
from tests.test_cc3_gradient import FORCE_TOL, KINDS
from tests.test_mlcc3_space_response import PHI_TOL, at_counts, clean, reselected

H2CO_TWIST = 'C 0 0 0.0; O 0.05 -0.03 1.25; H 0.12 0.943 -0.588; H -0.20 -0.943 -0.588'
NF_H2CO = 2
# (atom, axis) of the checked coordinates
H2CO_COORDS = ((0, 2), (1, 0), (2, 1), (3, 2))
# (CCSD (occupied, virtual), triples (occupied, virtual)) of the fixed spaces, and the re-selected counts
H2CO_SPACES = ((6, 20), (6, 13))
H2CO_COUNTS = (20, 13)
# a triples cut in a small occupation gap (ratio 0.013) and its steps, two coordinates
SMALL_GAP_COUNTS = (13, 5)
SMALL_GAP_STEPS = (1e-3, 5e-4, 2.5e-4)
SMALL_GAP_COORDS = ((0, 2), (2, 1))


def h2co(shift=None):
    m = gto.M(atom=H2CO_TWIST, basis='cc-pvdz', verbose=0)
    if shift is not None:
        m.set_geom_(m.atom_coords() + shift, unit='Bohr')
    mf = scf.RHF(m).density_fit(auxbasis=JKFIT)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle, mf.verbose = 1e-14, 1e-11, 200, 0
    mf.kernel()
    return m, mf


@pytest.mark.parametrize('kind', KINDS)
def test_cc3_forces_are_finite_differences(kind):
    assert test_cc3_gradient.fd_gate(h2co, NF_H2CO, H2CO_COORDS, kind) < FORCE_TOL


@pytest.mark.parametrize('kind', KINDS)
def test_multilevel_forces_are_finite_differences(kind):
    assert test_mlcc3_gradient.fd_gate(h2co, NF_H2CO, H2CO_SPACES, H2CO_COORDS, kind) < FORCE_TOL


@pytest.mark.parametrize('kind', KINDS)
def test_reselected_forces_are_finite_differences(kind):
    err, phi_err = test_mlcc3_space_response.fd_gate(h2co, NF_H2CO, H2CO_COUNTS, H2CO_COORDS, kind)
    assert err < FORCE_TOL
    assert phi_err < PHI_TOL


@pytest.mark.parametrize('coord', SMALL_GAP_COORDS)
def test_small_gap_force_matches_finite_differences(coord):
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
