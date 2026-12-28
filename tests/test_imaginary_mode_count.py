"""A numerical zero of the Hessian is not an imaginary mode; a soft one is.

Stretching springs on every pair of a planar molecule leave its out-of-plane
motion without a restoring force: an internal eigenvalue that is zero up to
rounding, whose sign the eigensolver picks (formaldehyde: -1.2e-16 of the
largest on one BLAS, the internal curvature +1.03e-16 Ha/Bohr^2 on another).
The R0 Hessian stages counted every omega < 0 as imaginary and refused such a
Hessian as a saddle. Pinned (`vibronic.imaginary_modes`):

  * that zero, with either sign, is not counted;
  * a negative eigenvalue at IMAGINARY_MODE_ZERO_REL of the largest is the
    boundary: just above it zero, just below it imaginary;
  * a soft imaginary mode of 5i cm^-1, the scale of finite-difference noise,
    is counted and so still refused.

FAILS on main 912ca224: the count was (omega < 0).sum().

One analysis decides and reports a Hessian at R0 (`vibronic.ground_mode_check`):
the count above, the curvature of each Eckart mode along its Cartesian
displacement (negative exactly where a mode is counted) and whether R0 is a
stationary point: in the gas phase read off the Hessian's rigid rotations
(`rotation_force`), in a medium the computed force, since a cavity whose sites
keep their directions in space costs energy to turn the molecule in.
The R0 stages counted in the mass-weighted Eckart frame and printed the
lowest curvature of the unweighted one, whose signs differ at a point that is
not stationary (acetaldehyde, LRC-wPBEh/def2-TZVPP at the CCSD structure:
-65.7 cm^-1 counted against +9.46e-4 Ha/Bohr^2 printed), and called it a
saddle point. Pinned on a rotation-invariant model energy (springs on every
pair of formaldehyde plus a linear term in the C-O distance, so R0 is not
stationary):

  * the force read off the Hessian is the model's analytic one;
  * the lowest curvature has the sign of the count, for either sign of the
    linear term;
  * a point that is not stationary is named so, and a stationary one is not.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerics.constants import HARTREE_TO_CM, IMAGINARY_MODE_ZERO_REL
from src.properties.vibronic import (UNKNOWN, ground_mode_check,
                                     ground_mode_words,
                                     imaginary_modes, normal_modes,
                                     rotation_force)
from tests.test_photophysics_scheme_b import spring_hessian

FORMALDEHYDE = 'C 0 0 0; O 0 0 1.205; H 0 0.943 -0.587; H 0 -0.943 -0.587'


def _modes(h, mol):
    omega, modes, masses, _ = normal_modes(None, mol, hess=h)
    return omega, modes, masses


def _with_eigenvalue(omega, k, ev):
    """`omega` with mode k's eigenvalue omega |omega| set to `ev`."""
    out = np.array(omega, float)
    out[k] = np.sign(ev) * np.sqrt(abs(ev))
    return out


def test_the_springs_leave_a_zero_and_it_is_not_imaginary():
    mol = gto.M(atom=FORMALDEHYDE, basis='sto-3g', verbose=0)
    omega, _, _ = _modes(spring_hessian(mol), mol)
    ev = omega * np.abs(omega)
    k = int(np.argmin(np.abs(ev)))
    assert abs(ev[k]) < 1e-12 * np.abs(ev).max()
    for sign in (1.0, -1.0):
        assert imaginary_modes(_with_eigenvalue(omega, k, sign * abs(ev[k]))).size == 0


def test_the_boundary_is_the_stated_fraction_of_the_largest():
    mol = gto.M(atom=FORMALDEHYDE, basis='sto-3g', verbose=0)
    omega, _, _ = _modes(spring_hessian(mol), mol)
    ev = omega * np.abs(omega)
    k, top = int(np.argmin(np.abs(ev))), np.abs(ev).max()
    edge = IMAGINARY_MODE_ZERO_REL * top
    assert imaginary_modes(_with_eigenvalue(omega, k, -0.5 * edge)).size == 0
    assert list(imaginary_modes(_with_eigenvalue(omega, k, -2.0 * edge))) == [k]


def test_a_soft_imaginary_mode_is_counted():
    """The zero mode set to 5i cm^-1: finite-difference noise's scale."""
    mol = gto.M(atom=FORMALDEHYDE, basis='sto-3g', verbose=0)
    omega, _, _ = _modes(spring_hessian(mol), mol)
    k = int(np.argmin(np.abs(omega)))
    soft = -(5.0 / HARTREE_TO_CM) ** 2
    assert list(imaginary_modes(_with_eigenvalue(omega, k, soft))) == [k]


def _model(mol, f, k=0.5, h=1e-5):
    """(gradient, Hessian by central differences of it) at R0 of springs of
    constant `k` on every pair at their R0 lengths plus f times the C-O
    distance: rotation invariant, stationary only for f = 0."""
    x0 = mol.atom_coords()
    n = len(x0)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    rest = {p: np.linalg.norm(x0[p[0]] - x0[p[1]]) for p in pairs}

    def grad(x):
        g = np.zeros_like(x)
        for i, j in pairs:
            v = x[i] - x[j]
            r = np.linalg.norm(v)
            c = 2.0 * k * (r - rest[(i, j)]) + (f if (i, j) == (0, 1) else 0.0)
            g[i] += c * v / r
            g[j] -= c * v / r
        return g
    hess = np.zeros((3 * n, 3 * n))
    for a in range(3 * n):
        d = np.zeros(3 * n)
        d[a] = h
        hess[:, a] = ((grad(x0 + d.reshape(n, 3)) - grad(x0 - d.reshape(n, 3)))
                      / (2 * h)).ravel()
    return grad(x0), 0.5 * (hess + hess.T)


def test_the_force_is_read_off_the_hessians_rotations():
    mol = gto.M(atom=FORMALDEHYDE, basis='sto-3g', verbose=0)
    for f in (-0.02, 0.0, 0.01):
        g, h = _model(mol, f)
        assert np.abs(rotation_force(h, mol.atom_coords()) - g).max() < 1e-9


def test_one_analysis_counts_reports_and_names_a_point_that_is_not_stationary():
    mol = gto.M(atom=FORMALDEHYDE, basis='sto-3g', verbose=0)
    for f in (-0.01, 0.01, 0.0):
        _, h = _model(mol, f)
        omega, modes, masses = _modes(h, mol)
        check = ground_mode_check(h, mol.atom_coords(), omega, modes, masses)
        assert check['negative_modes'] == imaginary_modes(omega).size
        assert (check['lowest_curvature'] < 0.0) == bool(
            check['negative_modes'])
        assert check['stationary'] == (f == 0.0)
        words = ground_mode_words(check)
        assert ('not a stationary point' in words) == (f != 0.0)
        assert check['rotation_force_max'] == pytest.approx(abs(f), abs=1e-9)


def test_the_rotations_hold_the_force_in_the_gas_phase_alone():
    """Hartree-Fock formaldehyde: the force read off the rotations is the
    gradient in the gas phase and misses it in a continuum, where the check
    goes by the force it is given."""
    mol = gto.M(atom=FORMALDEHYDE, basis='6-31g*', verbose=0)
    off = {}
    for medium in (None, 78.36):
        mf = scf.RHF(mol)
        if medium is not None:
            mf = mf.PCM()
            mf.with_solvent.eps = medium
        mf.conv_tol = 1e-12
        mf.run()
        h = mf.Hessian().kernel()
        g = mf.nuc_grad_method().kernel()
        off[medium] = np.abs(rotation_force(h, mol.atom_coords()) - g).max()
    print(f'rotations against the gradient, gas and water: {off}')
    assert off[None] < 1e-5
    assert off[78.36] > 1e-4
    omega, modes, masses, _ = normal_modes(None, mol, hess=h)
    where = (h, mol.atom_coords(), omega, modes, masses)
    bar = ground_mode_check(*where)['stationary_bar']
    for size, stationary in ((0.1 * bar, True), (10.0 * bar, False)):
        check = ground_mode_check(*where, force=np.full((mol.natm, 3), size))
        assert check['stationary'] is stationary
        assert check['force_max'] == pytest.approx(size)
        assert ('not a stationary point' in ground_mode_words(check)) is (
            not stationary)
    check = ground_mode_check(*where, force=UNKNOWN)
    assert check['stationary'] is None and check['force_max'] is None
    assert 'is not known' in ground_mode_words(check)


def test_a_numerical_zero_prints_no_negative_curvature():
    """The springs' zero mode set just inside the bar, negative: not
    counted, and its curvature reads zero, not a negative number."""
    mol = gto.M(atom=FORMALDEHYDE, basis='sto-3g', verbose=0)
    h = spring_hessian(mol)
    omega, modes, masses = _modes(h, mol)
    ev = omega * np.abs(omega)
    k = int(np.argmin(np.abs(ev)))
    omega = _with_eigenvalue(omega, k,
                             -0.5 * IMAGINARY_MODE_ZERO_REL * np.abs(ev).max())
    check = ground_mode_check(h, mol.atom_coords(), omega, modes, masses)
    assert check['negative_modes'] == 0
    assert check['lowest_curvature'] >= 0.0


if __name__ == '__main__':
    import pytest
    sys.exit(pytest.main([__file__, '-q']))
