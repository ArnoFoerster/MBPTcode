"""The derivative of the grid-subspace RPA bosons
(`gradients.gwbse.subspace_rpa_adjoint`) and the STEOM singles force on them
(`gradients.gwbse.steom_projected_adjoint.STEOMProjectedSurface`).

A quantity of the bosons, L = sum_S (Omega_S + c Omega_S^2) + sum_S rho_S^T
M rho_S (random symmetric M), a symmetric function of the bosons as the
STEOM root is (independent of each boson's sign and of the basis of a
degenerate group), is
differentiated by `SubspaceRPA.backward`:
- complete span, H2 cc-pVDZ (every grid point, the span the whole
  particle-hole space): Omega equals the dense RPA's to 1e-10 Ha, the grid
  adjoint is zero, and the adjoints on eps and B equal the central
  difference of the same L of the dense RPA (Richardson, 1e-4 and 5e-5) to
  1e-7 relative;
- water cc-pVDZ, ratio 5, subspace pivoted Cholesky cut 1e-8: along random directions of
  eps, B and the orbital values at the points, the reverse equals the central
  difference of the frozen forward (Richardson at 5e-4 and 2.5e-4) to three
  times that difference's own error estimate, its change from the Richardson
  limit at 1e-3 and 5e-4 plus the round-off of the forward measured at the
  point (`assert_fd_direction`); also with fewer singular vectors kept than
  the rows span, where kept and dropped ones mix;
- nuclear: water cc-pVDZ, HF, singlet S1, the smooth window, ratio 20,
  pivoted Cholesky cut 1e-8: two components of d omega / dR equal the central difference of
  `excitation` with the subspace frozen (Richardson, 1e-3 and 5e-4 bohr) to
  1e-8 Ha/bohr; a surface rebuilt from its points file holds the same
  choices; the file is refused at another cut and at another geometry;
- `steom_numerics`: the subspace cut STEOM_SUBSPACE_PRUNE_TOL (1e-10) by
  default, a named cut (1e-12, 1e-8) kept, the surface's numerics used as
  given; on formaldehyde cc-pVDZ HF S1, ratio 5, the force against the
  central difference to 1e-8 Ha/bohr at cut 1e-8, at the default and at
  1e-12, where the vectors' metric has a condition number of 1e13;
- on an ISDF-K mean field (formaldehyde cc-pVDZ, PBE0, tabulated grid
  '40,25,15,5'), every geometry's mean field fits on the reference's frames
  and pair layout (`MeanFieldSurface`, 7e-6 Ha from E_KS on its own
  covariant frames at the displaced point); at the reference and at a
  displaced geometry the total force, E_KS + Omega, equals the central
  difference of the total energy (Richardson, 1e-3 and 5e-4 bohr) to 2e-8
  Ha/bohr (on covariant frames: 1.4e-7 here, 1.4e-3 on def2-TZVPP).

Run: python tests/test_subspace_rpa_adjoint.py
"""
import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse.steom_projected_adjoint import (STEOM_SUBSPACE_PRUNE_TOL, STEOMProjectedSurface,
                                                        steom_numerics)
from src.gradients.gwbse.subspace_rpa_adjoint import SubspaceRPA, freeze_subspace
from src.gradients.rpa.df_factorization import df_factors
from src.SingleReference.GW.quasi_boson import RPA
from tests.molecules import WATER
from tests.pins import isdf_gradient_bar

CUTS = {'prune_tol': 1e-8}


def tight(mol):
    mf = scf.RHF(mol)
    mf.conv_tol, mf.conv_tol_grad, mf.verbose = 1e-12, 1e-9, 0
    return mf.run()


def boson_problem(atom, ratio, cuts=None):
    mol = gto.M(atom=atom, basis='cc-pvdz', verbose=0)
    mf = tight(mol)
    nocc = mol.nelectron // 2
    num = Numerics(isdf={'level': 'G2', 'subspace': dict(ratio=ratio, **(cuts or {}))})
    B = df_factors(mol, mf, 'cc-pvdz-ri').B
    fr = freeze_subspace(mol, mf.mo_coeff, mf.mo_energy, nocc, num.isdf)
    sub = SubspaceRPA(mol, mf.mo_coeff, mf.mo_energy, nocc, B, num.isdf, fr)
    rng = np.random.default_rng(3)
    M = rng.standard_normal((B.shape[0],) * 2)
    return sub, M + M.T, rng


#: the curvature of the energy term of L
C2 = 0.3


def value(omega, rho, M):
    return float(np.sum(omega + C2 * omega ** 2) + np.einsum('KS,KL,LS->', rho, M, rho))


def adjoints(sub, M):
    return sub.backward(2 * M @ sub.rho, 1.0 + 2 * C2 * sub.omega)


def central(f, x, d, h):
    return (f(x + h * d) - f(x - h * d)) / (2 * h)


def richardson(f, x, d, h):
    return (4 * central(f, x, d, h / 2) - central(f, x, d, h)) / 3


#: How many times its own error estimate a Richardson difference may miss by.
FD_ERROR_FACTOR = 3.0


def assert_fd_force(analytic, f, x, d, h=1e-3, floor=None, label=None):
    """An analytic force component against the Richardson limit of central
    differences at h/2 and h/4, to the larger of the ISDF force bar and
    FD_ERROR_FACTOR times that limit's own error estimate (its change from
    the limit at h and h/2), never to a literal. floor: a larger force bar
    where the surface's own is (the ISDF-K mean field's, 2e-8 Ha/Bohr)."""
    c = {k: central(f, x, d, h / k) for k in (1, 2, 4)}
    coarse = (4 * c[2] - c[1]) / 3
    fd = (4 * c[4] - c[2]) / 3
    bar = max(isdf_gradient_bar(), floor or 0.0,
              FD_ERROR_FACTOR * abs(fd - coarse))
    assert abs(analytic - fd) < bar, (label, analytic, fd, abs(fd - coarse), bar)


#: How many perturbations at the last bit of x measure the round-off of f.
FD_NOISE_SAMPLES = 4


def assert_fd_direction(analytic, f, x, d, h=1e-3, rng=None, label=None):
    """A directional derivative against the Richardson limit of central
    differences at h/2 and h/4, to FD_ERROR_FACTOR times that limit's error
    estimate: its change from the limit at h and h/2 (the truncation), plus
    the round-off the limit carries, 6 delta / h for a value f known to
    delta. delta is measured: the spread of f over FD_NOISE_SAMPLES copies
    of x moved in their last bits (the subspace's 1/sqrt(s) amplifies the
    rounding of its eigenvectors, so delta is far above one ulp of f). No
    literal. Returns (difference, bar)."""
    rng = np.random.default_rng(0) if rng is None else rng
    c = {k: central(f, x, d, h / k) for k in (1, 2, 4)}
    coarse = (4 * c[2] - c[1]) / 3
    fd = (4 * c[4] - c[2]) / 3
    eps = np.finfo(float).eps
    values = [f(x * (1 + eps * rng.choice((-1.0, 1.0), x.shape)))
              for _ in range(FD_NOISE_SAMPLES)] + [f(x)]
    delta = max(max(values) - min(values), eps * abs(values[-1]))
    bar = FD_ERROR_FACTOR * (abs(fd - coarse) + 6 * delta / h)
    assert abs(analytic - fd) < bar, (label, analytic, fd, abs(fd - coarse), delta, bar)
    return fd, bar


def test_complete_span_is_dense():
    sub, M, rng = boson_problem('H 0 0 0; H 0 0 0.74', None)
    nocc = sub.nocc
    assert sub.complete
    adj = adjoints(sub, M)
    assert np.abs(adj['x_bar']).max() == 0.0

    def dense(eps, B):
        Bov = B[:, :nocc, nocc:].reshape(B.shape[0], -1)
        d = (eps[nocc:][None, :] - eps[:nocc][:, None]).ravel()
        rpa = RPA(np.diag(d) + 2 * Bov.T @ Bov, 2 * Bov.T @ Bov)
        return rpa.omega, Bov @ rpa.exp_t @ rpa.eigAbar[1]

    om, _ = dense(sub.eps, sub.B)
    assert np.abs(np.sort(om) - np.sort(sub.omega)).max() < 1e-10
    d_eps = rng.standard_normal(sub.eps.size)
    fd = richardson(lambda e: value(*dense(e, sub.B), M), sub.eps, d_eps, 1e-4)
    assert abs(adj['eps_bar'] @ d_eps - fd) < 1e-7 * abs(fd)
    d_B = rng.standard_normal(sub.B.shape)
    d_B = d_B + d_B.transpose(0, 2, 1)
    fd = richardson(lambda b: value(*dense(sub.eps, b), M), sub.B, d_B, 1e-4)
    assert abs(np.sum(adj['B_bar'] * d_B) - fd) < 1e-7 * abs(fd)


@pytest.mark.parametrize('dropped', [False, True])
def test_reverse_against_differences(dropped):
    sub, M, rng = boson_problem(WATER, 5.0, CUTS)
    assert not sub.complete
    if dropped:
        # a smaller frozen dimension, cut at the widest gap among the last
        # quarter of the singular values, where the span is well defined
        n = len(sub.sigma)
        first = 3 * n // 4
        k = first + int(np.argmax(sub.sigma[first - 1:n - 1] / sub.sigma[first:n]))
        sub.frozen = replace(sub.frozen, dim=k)
        sub.solve(sub.eps, sub.B, sub.x)
        assert sub.omega.size == k < len(sub.keep)
    adj = adjoints(sub, M)
    base = [sub.eps.copy(), sub.B.copy(), sub.x.copy()]
    for i, key in enumerate(('eps_bar', 'B_bar', 'x_bar')):
        d = rng.standard_normal(base[i].shape)
        if key == 'B_bar':
            d = d + d.transpose(0, 2, 1)

        def f(xi):
            args = list(base)
            args[i] = xi
            s = sub.solve(*args)
            return value(s.omega, s.rho, M)

        an = float(np.sum(adj[key] * d))
        fd, bar = assert_fd_direction(an, f, base[i], d, label=key)
        sub.solve(*base)
        print(f'{key}: analytic {an:.12g}, Richardson {fd:.12g}, miss {abs(an - fd):.3e}, bar {bar:.3e}')


def test_nuclear_gradient(tmp_path):
    mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)
    num = Numerics(isdf={'level': 'G2', 'subspace': dict(ratio=20.0, **CUTS)},
                   bse={'nroots': 4})
    held = str(tmp_path / 'subspace.npz')
    surf = STEOMProjectedSurface(mol, 'singlet', 0, scf=tight, numerics=num,
                                 points_file=held)
    # a surface reading the file holds the same choices
    again = STEOMProjectedSurface(mol, 'singlet', 0, scf=tight, numerics=num,
                                  points_file=held)
    assert again.identity() == surf.identity()
    assert np.array_equal(again.frozen.sel, surf.frozen.sel)
    assert np.array_equal(again.frozen.keep, surf.frozen.keep)
    g, _, diags = surf.excitation_gradient()
    assert diags['translation_residual'] < 1e-10
    x0 = mol.atom_coords()
    for atom, comp in ((0, 2), (1, 1)):
        d = np.zeros_like(x0)
        d[atom, comp] = 1.0

        def f(x):
            return surf.excitation(mol.set_geom_(x, unit='Bohr', inplace=False))

        assert_fd_force(g[atom, comp], f, x0, d, label=(atom, comp))


CYANOGEN = 'N 0 0 -1.8500; C 0 0 -0.6900; C 0 0 0.6900; N 0 0 1.8500'


def rigidly_moved(mol):
    """`mol` turned by 7 degrees about (1, 2, 3) and shifted."""
    ax = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)
    k = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    th = np.deg2rad(7.0)
    rot = np.eye(3) + np.sin(th) * k + (1.0 - np.cos(th)) * k @ k
    x = mol.atom_coords()
    c = x.mean(axis=0)
    return mol.set_geom_((x - c) @ rot.T + c + np.array([0.3, -0.2, 0.1]), unit='Bohr',
                         inplace=False)


def test_a_linear_reference_has_its_force():
    mol = gto.M(atom=CYANOGEN, basis='cc-pvdz', verbose=0)
    num = steom_numerics(isdf={'level': 'G2', 'subspace': dict(ratio=5.0, **CUTS)}, bse={'nroots': 4})
    surf = STEOMProjectedSurface(mol, 'singlet', 0, scf=tight, numerics=num)
    assert surf.frozen.frames.body.mode == 'axial'
    g, _, _ = surf.excitation_gradient()
    x0 = mol.atom_coords()
    for atom, comp in ((0, 0), (0, 2)):
        d = np.zeros_like(x0)
        d[atom, comp] = 1.0

        def f(x):
            return surf.excitation(mol.set_geom_(x, unit='Bohr', inplace=False))

        assert_fd_force(g[atom, comp], f, x0, d, label=(atom, comp))


@pytest.mark.parametrize('atom', [WATER, CYANOGEN])
def test_a_rigid_motion_keeps_the_energy(atom):
    mol = gto.M(atom=atom, basis='cc-pvdz', verbose=0)
    num = steom_numerics(isdf={'level': 'G2', 'subspace': dict(ratio=5.0, **CUTS)}, bse={'nroots': 4})
    surf = STEOMProjectedSurface(mol, 'singlet', 0, scf=tight, numerics=num)
    assert abs(surf.excitation(rigidly_moved(mol)) - surf.excitation(mol)) < 1e-10


FORMALDEHYDE = 'C 0 0 -0.5296; O 0 0 0.6741; H 0 0.9348 -1.1165; H 0 -0.9348 -1.1265'


@pytest.mark.parametrize('change', ['cut', 'geometry'])
def test_a_points_file_of_other_settings_is_refused(tmp_path, change):
    mol = gto.M(atom=FORMALDEHYDE, basis='cc-pvdz', verbose=0)
    held = str(tmp_path / 'subspace.npz')

    def surface(at, cut):
        num = steom_numerics(isdf={'level': 'G2', 'subspace': {'ratio': 5.0, 'prune_tol': cut}},
                             bse={'nroots': 4})
        return STEOMProjectedSurface(at, 'singlet', 0, scf=tight, numerics=num, points_file=held)

    surface(mol, 1e-8)
    if change == 'cut':
        with pytest.raises(ValueError, match='other grid settings'):
            surface(mol, 1e-12)
    else:
        x = mol.atom_coords()
        x[0, 2] += 0.01
        with pytest.raises(ValueError, match='another geometry'):
            surface(mol.set_geom_(x, unit='Bohr', inplace=False), 1e-8)


def test_an_isdf_k_mean_field_stands_on_the_reference_frames():
    from src.gradients.mean_field_surface import MeanFieldSurface
    from src.photophysics import chain
    mol = gto.M(atom=FORMALDEHYDE, basis='cc-pvdz', verbose=0)
    scf_ = {'route': 'isdf', 'grid_level': '40,25,15,5', 'conv_tol': 1e-11,
            'conv_tol_grad': 1e-9, 'xc_grid': 3}
    num = steom_numerics(scf=scf_, isdf={'level': 'G2', 'subspace': dict(ratio=5.0, **CUTS)},
                         bse={'nroots': 4})
    fac = chain.mean_field_factory('pbe0', num, 4000, [], finish='diis', warm_start=None,
                                   span=(None, None))
    surf = STEOMProjectedSurface(mol, 'singlet', 0, scf=fac, numerics=num)
    x0 = mol.atom_coords()
    x1 = x0.copy()
    x1[0, 1] += 0.02
    x1[2, 2] -= 0.015

    def at(x):
        return mol.set_geom_(x, unit='Bohr', inplace=False)

    # the mean field away from the reference is the ground-state surface's,
    # on R0's frames (7e-6 Ha from the one on its own covariant frames)
    ground = MeanFieldSurface(mol, fac, mf=fac(mol), own=True, numerics=num)
    ground.frozen_frames()
    assert abs(surf.mean_field(at(x1))[1].e_tot - ground.mean_field(at(x1))[1].e_tot) < 1e-10
    for x in (x0, x1):
        g, _, _ = surf.total_gradient(at(x))
        for atom, comp in ((0, 1), (0, 2), (2, 1)):
            d = np.zeros_like(x0)
            d[atom, comp] = 1.0

            def f(y):
                return surf.total_energy(at(y))

            assert_fd_force(g[atom, comp], f, x, d, floor=2e-8,
                            label=(atom, comp))


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))


def test_default_cut_and_its_force():
    """steom_numerics cuts the subspace at STEOM_SUBSPACE_PRUNE_TOL, a cut
    named (1e-12, 1e-8) is kept, the surface uses its numerics as given, and
    the force on formaldehyde (cc-pVDZ, HF, S1, ratio 5) equals the central
    difference to 1e-8 Ha/bohr at cut 1e-8, at the default and at 1e-12."""
    mol = gto.M(atom='C 0 0 -0.5296; O 0 0 0.6741; H 0 0.9348 -1.1165; H 0 -0.9348 -1.1265',
                basis='cc-pvdz', verbose=0)
    for cut in (1e-12, 1e-8):
        named = steom_numerics(isdf={'level': 'G2', 'subspace': {'ratio': 5.0, 'prune_tol': cut}},
                               bse={'nroots': 4})
        assert named.isdf.subspace.prune_tol == cut
        kept = STEOMProjectedSurface(mol, 'singlet', 0, scf=tight, numerics=named)
        assert kept.numerics.isdf.subspace.prune_tol == cut
    plain = Numerics(isdf={'level': 'G2', 'subspace': {'ratio': 5.0, 'prune_tol': 1e-12}})
    assert STEOMProjectedSurface(mol, 'singlet', 0, scf=tight,
                                 numerics=plain).numerics is plain
    num = steom_numerics(isdf={'level': 'G2', 'subspace': {'ratio': 5.0}}, bse={'nroots': 4})
    assert num.isdf.subspace.prune_tol == STEOM_SUBSPACE_PRUNE_TOL == 1e-10
    loose = steom_numerics(isdf={'level': 'G2', 'subspace': dict(ratio=5.0, **CUTS)}, bse={'nroots': 4})
    x0 = mol.atom_coords()
    tightest = steom_numerics(isdf={'level': 'G2', 'subspace': {'ratio': 5.0, 'prune_tol': 1e-12}},
                              bse={'nroots': 4})
    for used in (loose, num, tightest):
        surf = STEOMProjectedSurface(mol, 'singlet', 0, scf=tight, numerics=used)
        g, _, _ = surf.excitation_gradient()
        for atom, comp in ((0, 2), (2, 2)):
            d = np.zeros_like(x0)
            d[atom, comp] = 1.0

            def f(x):
                return surf.excitation(mol.set_geom_(x, unit='Bohr', inplace=False))

            assert_fd_force(g[atom, comp], f, x0, d,
                            label=(used.isdf.subspace.prune_tol, atom, comp))
