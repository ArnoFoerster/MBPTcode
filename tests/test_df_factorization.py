"""The density-fitted factorization of the cubic chain's interaction
(`gradients.rpa.df_factorization`) and its nuclear branch.

The target is a test functional of the factors, the shape every target of
the chain hands the branch,

    f(eps, B) = sum_P sum_pq g(e_p) g(e_q) B[P,p,q]^2 + sum_p sin(e_p),
    g(e) = exp(-e^2)

(B enters squared, so the orbitals' signs do not move it; the weights are
functions of the orbital energies, so a rotation inside a degenerate set
does not either, as no physical target's does). Its adjoints are
B_bar = 2 g g^T B and eps_bar_p = 2 g'(e_p) sum_q g(e_q) sum_P B[P,p,q]^2 +
cos(e_p), and the force runs through the one orbital-response Lagrangian
every chain closes, the three-centre and the two-centre branches.

Gates, PBE0 on a density-fitted mean field (cc-pVDZ, cc-pVDZ-JKFIT for J and
K, cc-pVDZ-RI for the factors, XC grid 4), water and formaldehyde:
  * the analytic force within 2e-6 x max(1, max |force|) of the central
    difference of f at 1e-3 Angstrom (SCF at 1e-12), every Cartesian
    coordinate (the forces of f reach 3 Ha/Bohr, where the difference's own
    floor is a few 1e-6);
  * the factor reproduces the fitted four-index integrals,
    (pq|rs) = sum_P B[P,p,q] B[P,r,s], to rounding against pyscf's DF;
  * the force sums to zero over the atoms.
"""
import numpy as np
import pytest
from pyscf import df as pyscf_df
from pyscf import dft, gto

from src.Base.numerics.constants import BOHR_TO_ANGSTROM
from src.Base.numerics.numerics import Numerics
from src.gradients.rpa.df_factorization import (df_auxbasis, df_factors,
                                                df_nuclear_gradient)
from tests.molecules import WATER

FORMALDEHYDE = 'C 0 0 -0.6; O 0 0 0.6; H 0 0.94 -1.18; H 0 -0.94 -1.18'
BASIS = 'cc-pvdz'
STEP = 1e-3
BAR = 2e-6


def molecule(atom, shift=None):
    mol = gto.M(atom=atom, basis=BASIS, verbose=0)
    if shift is not None:
        ia, x, h = shift
        c = mol.atom_coords(unit='Angstrom')
        c[ia, x] += h
        mol = gto.M(atom=[(mol.atom_symbol(i), c[i]) for i in range(mol.natm)],
                    basis=BASIS, verbose=0)
    return mol


def mean_field(mol):
    mf = dft.RKS(mol, xc='pbe0').density_fit(auxbasis=f'{BASIS}-jkfit')
    mf.grids.level = 4
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-10, 200
    mf.kernel()
    assert mf.converged
    return mf


def functional(mol, numerics):
    """(f, mf, factors, eps_bar, B_bar) at `mol`."""
    mf = mean_field(mol)
    f = df_factors(mol, mf, df_auxbasis(mol, numerics))
    g = np.exp(-f.eps ** 2)
    value = float(np.einsum('p,q,Ppq->', g, g, f.B ** 2) + np.sin(f.eps).sum())
    eps_bar = (2.0 * (-2.0 * f.eps * g) * (np.einsum('Ppq->pq', f.B ** 2) @ g)
               + np.cos(f.eps))
    B_bar = 2.0 * (g[:, None] * g[None, :])[None] * f.B
    return value, mf, f, eps_bar, B_bar


@pytest.mark.parametrize('atom', [WATER, FORMALDEHYDE],
                         ids=['water', 'formaldehyde'])
def test_force_is_the_functionals_central_difference(atom):
    numerics = Numerics()
    mol = molecule(atom)
    _, mf, f, eps_bar, B_bar = functional(mol, numerics)
    grad, diags = df_nuclear_gradient(mol, mf, f, eps_bar, B_bar,
                                      numerics=numerics)
    worst = 0.0
    for ia in range(mol.natm):
        for x in range(3):
            plus = functional(molecule(atom, (ia, x, STEP)), numerics)[0]
            minus = functional(molecule(atom, (ia, x, -STEP)), numerics)[0]
            fd = (plus - minus) / (2.0 * STEP / BOHR_TO_ANGSTROM)
            worst = max(worst, abs(grad[ia, x] - fd))
    print(f'\nmax |analytic - FD| {worst:.2e}; branches orbital '
          f'{diags["branch_orbital"]:.2e} integrals '
          f'{diags["branch_integrals"]:.2e}; net force '
          f'{diags["translation_residual"]:.1e}')
    assert worst <= BAR * max(1.0, float(np.abs(grad).max()))
    assert diags['translation_residual'] <= 1e-8


def test_factor_reproduces_the_fitted_integrals():
    numerics = Numerics()
    mol = molecule(WATER)
    mf = mean_field(mol)
    auxbasis = df_auxbasis(mol, numerics)
    assert auxbasis == f'{BASIS}-ri'
    f = df_factors(mol, mf, auxbasis)
    C = mf.mo_coeff
    ref = pyscf_df.DF(mol, auxbasis=auxbasis).get_mo_eri((C, C, C, C),
                                                         compact=False)
    nmo = C.shape[1]
    got = np.einsum('Ppq,Prs->pqrs', f.B, f.B).reshape(nmo * nmo, nmo * nmo)
    assert np.abs(got - ref).max() <= 1e-10
