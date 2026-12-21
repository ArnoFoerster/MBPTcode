"""Analytic multilevel CC3 forces at a fixed orbital space (gradients.cc3.mlcc3_gradient): the finite-difference
gate and the limits.

The space: every occupied orbital in both spaces; the virtuals from the natural orbitals of the CC2 ground-state
doubles at the reference geometry (CCSD space the leading va, triples space the leading vt of them), CARRIED along
the displacement (mlcc3_gradient.carried_rotation: the reference's AO virtual vectors projected on each displaced
geometry's virtual space, orthonormalized together, each group semicanonical). The differenced energies come from the
PRODUCTION multilevel solvers (mlcc.multilevel.MLCC3, ground and root residual 1e-11) on the carried space; the
analytic forces stand on the oracle. Molecules as tests/test_cc3_gradient.py: water 6-31G, one frozen core, CCSD
4 occupied / 6 virtual, triples 4 / 4; formaldehyde twisted, cc-pVDZ, two frozen cores, CCSD 6 / 20, triples 6 / 13;
correlation fit cc-pvdz-ri, JK fit cc-pvdz-jkfit. Checks:

  1. water: S0, S1 and T1 forces against five-point central differences of the energy (h = 1e-3 Bohr) on four
     coordinates, to 1e-8 Ha/Bohr;
  2. water limits: with empty spaces the force is the production CC2 force (gradients.cc2.cc2_gradient), the virtuals
     rotated at random, so the rotation back to the canonical orbitals is checked; with every orbital in both spaces
     it is the CC3 force (gradients.cc3.cc3_gradient); S0 and T1, to 1e-10 Ha/Bohr;
  3. formaldehyde (slow): S0, S1 and T1 forces against five-point differences on four coordinates, to 1e-8 Ha/Bohr.

Run: python -m pytest tests/test_mlcc3_gradient.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.SingleReference.CC.mlcc.multilevel import MLCC3
from src.gradients.cc2.cc2_gradient import cc2_force
from src.gradients.cc3.cc3_gradient import CC3Reference, cc3_force
from src.gradients.cc3.mlcc3_gradient import (MLCC3Reference, ao_virtuals, carried_rotation, cc2_natural_rotation,
                                              mlcc3_force)
from tests.adc_common import AUX, NF, five_point
from tests.test_cc3_gradient import (FD_STEP, FORCE_TOL, H2CO_COORDS, KINDS, NF_H2CO, NUMERICS, WATER_COORDS, h2co,
                                     water)

LIMIT_TOL = 1e-10
# (CCSD (occupied, virtual), triples (occupied, virtual)) of each molecule
WATER_SPACES = ((4, 6), (4, 4))
H2CO_SPACES = ((6, 20), (6, 13))


def reference(mol, mf, nf, spaces):
    (ccsd, t3) = spaces
    u = cc2_natural_rotation(CC3Reference(mol, mf, nf, AUX, NUMERICS), ccsd[1], t3[1])
    return MLCC3Reference(mol, mf, nf, AUX, u, ccsd, t3, NUMERICS)


def total(mol, mf, nf, spaces, vectors, kind):
    """E of the production multilevel CC3 (kind None: ground state; else plus the lowest root of that spin) on the
    space the AO virtual vectors carry to this geometry."""
    ccsd, t3 = spaces
    ref = MLCC3Reference(mol, mf, nf, AUX, carried_rotation(mol, mf, nf, vectors, ccsd, t3), ccsd, t3, NUMERICS)
    d = ref.space('singlet')
    e = mf.e_tot + MLCC3(d).ground()
    if kind is None:
        return e
    ds = ref.space(kind)
    ds.share_ground_state(d)
    return e + MLCC3(ds).roots(ref.starts(kind, 1))[0]['omega']


def fd_gate(build, nf, spaces, coords, kind):
    mol, mf = build()
    ref = reference(mol, mf, nf, spaces)
    g, _ = mlcc3_force(ref, spin=kind, nstates=1)
    vectors = ao_virtuals(ref)
    errs = []
    for a, x in coords:
        def fn(h, a=a, x=x):
            s = np.zeros((mol.natm, 3))
            s[a, x] = h
            return total(*build(s), nf, spaces, vectors, kind)
        fd = five_point(fn, FD_STEP)
        errs.append(abs(g[a, x] - fd))
        print(f'  {kind or "S0"} atom {a} axis {x}: analytic {g[a, x]:.12f} FD {fd:.12f} diff {g[a, x] - fd:.2e}')
    return max(errs)


@pytest.mark.parametrize('kind', KINDS)
def test_water_forces_are_finite_differences(kind):
    assert fd_gate(water, NF, WATER_SPACES, WATER_COORDS, kind) < FORCE_TOL


@pytest.mark.parametrize('kind', [None, 'triplet'])
def test_water_limits_are_cc2_and_cc3(kind):
    mol, mf = water()
    no, n = mol.nelectron // 2 - NF, mf.mo_coeff.shape[1] - NF
    nv = n - no
    rng = np.random.default_rng(1)
    u = np.eye(n)
    u[no:, no:] = np.linalg.qr(np.eye(nv) + 0.2 * rng.standard_normal((nv, nv)))[0]
    empty = MLCC3Reference(mol, mf, NF, AUX, u, (0, 0), (0, 0), NUMERICS)
    g, _ = mlcc3_force(empty, spin=kind, nstates=1)
    g2, _ = cc2_force(mol, mf, NF, AUX, spin=kind, root=0, numerics=NUMERICS)
    print(f'  {kind or "S0"} empty spaces - CC2: {np.abs(g - g2).max():.1e}')
    assert np.abs(g - g2).max() < LIMIT_TOL
    full = reference(mol, mf, NF, ((no, nv), (no, nv)))
    g, _ = mlcc3_force(full, spin=kind, nstates=1)
    g3, _ = cc3_force(mol, mf, NF, AUX, spin=kind, nstates=1, numerics=NUMERICS)
    print(f'  {kind or "S0"} full spaces - CC3: {np.abs(g - g3).max():.1e}')
    assert np.abs(g - g3).max() < LIMIT_TOL


@pytest.mark.parametrize('kind', KINDS)
def test_formaldehyde_forces_are_finite_differences(kind):
    assert fd_gate(h2co, NF_H2CO, H2CO_SPACES, H2CO_COORDS, kind) < FORCE_TOL
