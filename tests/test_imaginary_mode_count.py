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
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from pyscf import gto

from src.Base.numerics.constants import HARTREE_TO_CM, IMAGINARY_MODE_ZERO_REL
from src.properties.vibronic import imaginary_modes, normal_modes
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


if __name__ == '__main__':
    import pytest
    sys.exit(pytest.main([__file__, '-q']))
