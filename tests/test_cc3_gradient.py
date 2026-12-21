"""Analytic CC3 forces on the dense oracle Lagrangian (gradients.cc3.cc3_gradient): the finite-difference gate.

Water 6-31G (bent, non-symmetric), one frozen core; formaldehyde twisted and pyramidalized (test_cc2_gradient's
geometry), cc-pVDZ, two frozen cores; correlation fit cc-pvdz-ri, JK fit cc-pvdz-jkfit. The energies are E_CC3 = E_HF
+ E_c (S0) and E_CC3 + omega of the lowest root of each spin (S1, T1). The analytic forces stand on the oracle
(ground state and roots polished on it); the differenced energies come from the production ee-cc3 solvers
(cc3.model.CC3) converged to 1e-11 (ground-state residual and root residual norm), which reproduce the oracle's energies
to about 1e-13 Ha on water, so the gate also checks the oracle against the production CC3. Checks:

  1. water: the S0, S1 and T1 forces against five-point central differences of the energy (h = 1e-3 Bohr, SCF
     gradient 1e-12) on four coordinates, to 1e-8 Ha/Bohr;
  2. water: the relaxed CC3 density of S0, S1 and T1 (D_HF + gamma) is the five-point finite-field derivative of the
     energy along a dipole field (h -> h + F mu_z, F step 1e-3 au), to 1e-9;
  3. formaldehyde (twisted, cc-pVDZ, slow): the S0, S1 and T1 forces against five-point differences on four
     coordinates, to 1e-8 Ha/Bohr.

Run: python -m pytest tests/test_cc3_gradient.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerics.numerics import Numerics
from src.SingleReference.CC.cc2.model import CC2
from src.SingleReference.CC.cc3.model import CC3
from src.gradients.cc3.cc3_gradient import CC3Reference, cc3_force, lagrangian_pieces
from src.gradients import df_correlation_force as dcf
from tests.adc_common import ATOMS, AUX, JKFIT, NF, five_point, make_scf_tight, molecule

H2CO_TWIST = 'C 0 0 0.0; O 0.05 -0.03 1.25; H 0.12 0.943 -0.588; H -0.20 -0.943 -0.588'
NF_H2CO = 2
FD_STEP = 1e-3
FIELD_STEP = 1e-3
FORCE_TOL = 1e-8
DENSITY_TOL = 1e-9
KINDS = (None, 'singlet', 'triplet')
# the ee-cc3 solves converged tightly: they give the differenced energies, and the oracle's polish starts from them
NUMERICS = Numerics(cc3={'ground_conv_tol': 1e-11, 'root_residual_tol': 1e-11, 'cc2_root_residual': 1e-11})
# (atom, axis) of the checked coordinates
WATER_COORDS = ((0, 0), (0, 2), (1, 1), (2, 2))
H2CO_COORDS = ((0, 2), (1, 0), (2, 1), (3, 2))


def h2co(shift=None):
    m = gto.M(atom=H2CO_TWIST, basis='cc-pvdz', verbose=0)
    if shift is not None:
        m.set_geom_(m.atom_coords() + shift, unit='Bohr')
    mf = scf.RHF(m).density_fit(auxbasis=JKFIT)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle, mf.verbose = 1e-14, 1e-11, 200, 0
    mf.kernel()
    return m, mf


def water(shift=None, field=0.0):
    mol = molecule(ATOMS, shift)
    mf = make_scf_tight(mol)
    if field:
        h = mf.get_hcore() + field * dipole_z(mol)
        mf.get_hcore = lambda *args: h
    mf.kernel()
    return mol, mf


def dipole_z(mol):
    return -mol.intor('int1e_r', comp=3)[2]


def total(mol, mf, nf, kind):
    """E_CC3 (kind None) or E_CC3 + omega of the lowest root of spin `kind` from the production ee-cc3 solvers."""
    ref = CC3Reference(mol, mf, nf, AUX, NUMERICS)
    d = ref.space('singlet')
    e = mf.e_tot + CC3(d).ground()
    if kind is None:
        return e
    ds = ref.space(kind)
    CC2(ds).ground()
    starts = [(r['omega'], r['r1'], r['r2']) for r in CC2(ds).roots(1)]
    ds.share_ground_state(d)
    return e + CC3(ds).roots(starts)[0]['omega']


def fd_gate(build, nf, coords, kind):
    mol, mf = build()
    g, info = cc3_force(mol, mf, nf, AUX, spin=kind, nstates=1, numerics=NUMERICS)
    natm = mol.natm
    errs = []
    for a, x in coords:
        def fn(h, a=a, x=x):
            s = np.zeros((natm, 3))
            s[a, x] = h
            m, f = build(s)
            return total(m, f, nf, kind)
        fd = five_point(fn, FD_STEP)
        errs.append(abs(g[a, x] - fd))
        print(f'  {kind or "S0"} atom {a} axis {x}: analytic {g[a, x]:.12f} FD {fd:.12f} diff {g[a, x] - fd:.2e}')
    return max(errs)


@pytest.mark.parametrize('kind', KINDS)
def test_water_forces_are_finite_differences(kind):
    assert fd_gate(water, NF, WATER_COORDS, kind) < FORCE_TOL


@pytest.mark.parametrize('kind', KINDS)
def test_water_relaxed_density_is_the_field_derivative(kind):
    mol, mf = water()
    ref = CC3Reference(mol, mf, NF, AUX, NUMERICS)
    ref.ground()
    states = []
    if kind is not None:
        r = ref.roots(kind, 1)[0]
        states = [(1.0, r, r)]
    gamma0, Gam, _ = lagrangian_pieces(ref, states)
    closed = dcf.relax(mf, mol, ref.ri.B, gamma0, Gam, NF, None, ref.numerics, None)
    C = mf.mo_coeff
    dm = mf.make_rdm1() + C @ closed.gamma @ C.T
    analytic = np.sum(dm * dipole_z(mol))

    def fn(F):
        m, f = water(field=F)
        return total(m, f, NF, kind)
    fd = five_point(fn, FIELD_STEP)
    print(f'  {kind or "S0"} dipole: analytic {analytic:.12f} FD {fd:.12f} diff {analytic - fd:.2e}')
    assert abs(analytic - fd) < DENSITY_TOL


@pytest.mark.parametrize('kind', KINDS)
def test_formaldehyde_forces_are_finite_differences(kind):
    assert fd_gate(h2co, NF_H2CO, H2CO_COORDS, kind) < FORCE_TOL
