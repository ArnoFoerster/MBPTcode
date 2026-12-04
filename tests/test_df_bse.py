"""BSE@GW on the density-fitted factor (`gradients.gwbse.bse_df`).

The target is a root Omega_n of the Casida problem on B, the quasiparticle
energies eps + s (a fixed scissor s: the quasiparticle pass is gated on its
own, `test_df_quasiparticle`) on the diagonal and W_aux = [1 - chi0(0)]^-1 of
the mean field in the kernel, its time grid frozen at the reference.

Gates, PBE0 on a density-fitted mean field (cc-pVDZ, cc-pVDZ-JKFIT for J and
K, cc-pVDZ-RI for the factors, XC grid 4):
  * the matrix-free Davidson roots are the dense diagonalization's of the same
    A (and A, B) to 1e-10 Ha;
  * handed the same quasiparticle energies, the roots are `solve_bse_df`'s
    (the route's own driver on pyscf's Cholesky-gauge factor, a mean field
    fitted in cc-pVDZ-RI, the static chi0 summed directly) to 1e-14 Ha
    absolute: the auxiliary gauge rotates B and W_aux together and leaves
    the roots, so the two Cholesky/square-root gauges agree to rounding,
    not bit for bit;
  * the force of the lowest singlet (Tamm-Dancoff and full), of the lowest
    triplet (Tamm-Dancoff), and of the interstate element <S1| dH |S2>
    between the reference's Casida vectors (orbital phases aligned), within
    2e-6 of the central difference (1e-3 Angstrom, 5e-4 for the interstate
    element; SCF at 1e-12), water; the lowest singlet (Tamm-Dancoff)
    on formaldehyde; the static chi0 on the time grid and summed directly.
"""
import numpy as np
import pytest
from pyscf import dft, gto

from src.Base.numerics.numerics import Numerics
from src.SingleReference.BSE.solve import solve_bse_df
from src.SingleReference.LinearResponse.space_time import static_screening_grid
from src.gradients.gwbse.bse_df import (df_bse_backward, df_bse_solve,
                                        df_interstate_backward,
                                        df_screening_backward,
                                        df_static_screening)
from src.gradients.rpa.df_factorization import (df_auxbasis, df_factors,
                                                df_nuclear_gradient)
from tests.molecules import WATER
from tests.test_df_factorization import FORMALDEHYDE, molecule
from tests.test_df_space_time import BAR, factors_at, fd_gradient


def scissor(eps, nocc):
    return np.asarray(eps) + np.where(np.arange(len(eps)) < nocc, -0.02, 0.03)


def roots(f, nocc, w_grid, spin, tda, numerics):
    W = df_static_screening(f.B, f.eps, nocc, w_grid)
    om, xn, yn = df_bse_solve(f.B, scissor(f.eps, nocc), W, nocc,
                              numerics=numerics, spin=spin, tda=tda)
    return om, xn, yn, W


@pytest.mark.parametrize('tda', [True, False], ids=['tda', 'full'])
def test_davidson_roots_are_the_dense_ones(tda):
    mol, mf, f = factors_at(WATER)
    nocc, nmo = mol.nelectron // 2, len(f.eps)
    om, _, _, W = roots(f, nocc, static_screening_grid(f.eps, nocc),
                        'singlet', tda, Numerics())
    no, nv = nocc, nmo - nocc
    eqp = scissor(f.eps, nocc)
    Bov = f.B[:, :no, no:].reshape(-1, no * nv)
    W_ijab = np.einsum('Pij,PQ,Qab->ijab', f.B[:, :no, :no], W,
                       f.B[:, no:, no:])
    d = (eqp[None, no:] - eqp[:no, None]).ravel()
    A = (np.diag(d) + 2 * Bov.T @ Bov
         - W_ijab.transpose(0, 2, 1, 3).reshape(no * nv, no * nv))
    if tda:
        ref = np.linalg.eigvalsh(A)
    else:
        Bvo = f.B[:, no:, :no]
        W_ajbi = np.einsum('Paj,PQ,Qbi->ajbi', Bvo, W, Bvo)
        Bb = 2 * Bov.T @ Bov - np.einsum('ajbi->iajb', W_ajbi).reshape(
            no * nv, no * nv)
        ref = np.sort(np.sqrt(np.linalg.eigvals((A - Bb) @ (A + Bb)).real))
    n = len(om)
    assert np.abs(om - ref[:n]).max() <= 1e-10


def test_roots_are_solve_bse_dfs_on_its_gauge():
    mol = molecule(WATER)
    numerics = Numerics()
    auxbasis = df_auxbasis(mol, numerics)
    mf = dft.RKS(mol, xc='pbe0').density_fit(auxbasis=auxbasis)
    mf.grids.level = 4
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-10
    mf.kernel()
    nocc = mol.nelectron // 2
    f = df_factors(mol, mf, auxbasis)
    eqp = scissor(f.eps, nocc)
    W = df_static_screening(f.B, f.eps, nocc)        # chi0(0) summed directly
    om, _, _ = df_bse_solve(f.B, eqp, W, nocc, numerics=numerics, tda=True)
    ref, _, _, _ = solve_bse_df(mf, mol, nocc, numerics=numerics, qp=eqp,
                                tda=True)
    n = min(len(om), len(ref))
    print(f'\nroots {om[:n]}; max |chain - solve_bse_df| '
          f'{np.abs(om[:n] - np.sort(ref)[:n]).max():.2e} Ha')
    assert np.abs(om[:n] - np.sort(ref)[:n]).max() <= 1e-14


CASES = [(WATER, 'singlet', True, 'tau', None),
         (WATER, 'singlet', False, 'tau', None),
         (WATER, 'triplet', True, 'tau', None),
         (WATER, 'singlet', True, 'direct', None),
         (WATER, 'singlet', True, 'tau', (0, 1)),
         (FORMALDEHYDE, 'singlet', True, 'tau', None)]


@pytest.mark.parametrize('atom,spin,tda,chi0,pair', CASES,
                         ids=['water-S1-tda', 'water-S1-full', 'water-T1-tda',
                              'water-S1-tda-direct', 'water-S1S2-tda',
                              'formaldehyde-S1-tda'])
def test_root_force_is_its_central_difference(atom, spin, tda, chi0, pair):
    numerics = Numerics()
    mol, mf, f = factors_at(atom)
    nocc = mol.nelectron // 2
    w_grid = static_screening_grid(f.eps, nocc) if chi0 == 'tau' else None
    om, xn, yn, W = roots(f, nocc, w_grid, spin, tda, numerics)
    if pair is None:
        e_bar, B_bar, W_bar = df_bse_backward(0, f.B, scissor(f.eps, nocc),
                                              W, nocc, xn, yn, spin=spin)
    else:
        e_bar, B_bar, W_bar = df_interstate_backward(
            *pair, f.B, scissor(f.eps, nocc), W, nocc, xn, yn, spin=spin)
    e2, B2 = df_screening_backward(W, W_bar, f.B, f.eps, nocc, w_grid)
    grad, diags = df_nuclear_gradient(mol, mf, f, e_bar + e2, B_bar + B2,
                                      numerics=numerics)
    ref = (xn, yn)

    def target(shift):
        mol_s, _, g = factors_at(atom, shift)
        o, x, y, Wg = roots(g, nocc, w_grid, spin, tda, numerics)
        if pair is None:
            return o[0]
        # <m| H(R) |n> with the reference's vectors: the interstate element
        # is the derivative of H between FIXED states, on orbitals whose
        # signs follow the reference's
        align_phases(g, mol, f.C, mol_s)
        return interstate_value(g, Wg, nocc, ref, pair, spin, tda)
    # the fixed-vector element's difference is the more curved one: its
    # truncation error at 1e-3 Angstrom reaches 4e-6 and falls as h^2
    fd = fd_gradient(target, mol, step=5e-4 if pair is not None else 1e-3)
    worst = np.abs(grad - fd).max()
    print(f'\n{spin} tda={tda} chi0={chi0} pair={pair}: Omega {om[:3]}; '
          f'max |analytic - FD| {worst:.2e}, max |force| '
          f'{np.abs(grad).max():.2e}')
    assert worst <= BAR
    assert diags['translation_residual'] <= 1e-8


def align_phases(g, mol0, C0, mol):
    """Each orbital of the factors `g` (at `mol`) given the sign of its
    overlap with the reference orbital of the same index (`C0` at `mol0`),
    B flipped with it: a fixed Casida vector reads the same states."""
    s12 = gto.intor_cross('int1e_ovlp', mol0, mol)
    signs = np.sign(np.einsum('mp,mn,np->p', C0, s12, g.C))
    g.B *= signs[None, :, None] * signs[None, None, :]
    g.C = g.C * signs[None, :]


def interstate_value(f, W, nocc, vectors, pair, spin, tda):
    """<m| H |n> = x_m^T A x_n + y_m^T A y_n + x_m^T B y_n + y_m^T B x_n on
    the factors `f`, with the reference's Casida vectors: what the
    interstate adjoint differentiates (dH between fixed states)."""
    xn, yn = vectors
    m, n = pair
    nmo = len(f.eps)
    no, nv = nocc, nmo - nocc
    eqp = scissor(f.eps, nocc)
    kappa = 2.0 if spin == 'singlet' else 0.0
    Bov = f.B[:, :no, no:].reshape(-1, no * nv)
    W_ijab = np.einsum('Pij,PQ,Qab->ijab', f.B[:, :no, :no], W,
                       f.B[:, no:, no:])
    d = (eqp[None, no:] - eqp[:no, None]).ravel()
    A = (np.diag(d) + kappa * Bov.T @ Bov
         - W_ijab.transpose(0, 2, 1, 3).reshape(no * nv, no * nv))
    value = xn[:, m] @ A @ xn[:, n] + yn[:, m] @ A @ yn[:, n]
    if not tda:
        Bvo = f.B[:, no:, :no]
        W_ajbi = np.einsum('Paj,PQ,Qbi->ajbi', Bvo, W, Bvo)
        Bb = kappa * Bov.T @ Bov - np.einsum('ajbi->iajb', W_ajbi).reshape(
            no * nv, no * nv)
        value += xn[:, m] @ Bb @ yn[:, n] + yn[:, m] @ Bb @ xn[:, n]
    return float(value)
