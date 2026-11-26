"""Derivative couplings over degenerate orbital pairs against a finite
difference, on s-triazine (D3h), PBE0/cc-pVDZ, six singlet roots, the test
ISDF grid.

Every degenerate orbital pair of s-triazine is split by the XC grid alone
(1e-8 to 1e-6 Ha) and lies inside COUPLING_DEGENERACY_TOL, so both terms of
every coupling hold its rotation at zero. Roots 1 and 2 are a degenerate pair
(0.5 uHa apart); roots 0 and 3 are not. Along one seeded direction u,

    d_mn . u = [ <m(R0)|n(R0 + h u)> - <m(R0)|n(R0 - h u)> ] / 2h,

Richardson-extrapolated from h and 2h (h = NUCLEAR_FD_STEP), the ket n
non-degenerate so that it is followed, the bra m at R0 any root:

- between the two non-degenerate roots, d_03 and d_30 agree with it within
  1e-3 of the difference (2e-4 measured);
- with a member of the degenerate pair as the bra, d_10 and d_20 within 1e-2
  (0.3 and 0.4 percent measured), and flagged 'coupling_degenerate_state':
  the amplitude term misses the self-energy's and the screening's dependence
  on the held pairs' Fock elements (`derivative_coupling`).

Before the hold every coupling here with root 0 or 3 was refused; with the
canonical rotation kept on the pairs split above 1e-8 Ha it was off by a
factor up to 250; without the groups' Fock partial on the held pairs d_03
missed by 6 percent.
"""
import numpy as np
import pytest
from pyscf import dft, gto

from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import NUCLEAR_FD_STEP
from src.Base.numerics.numerics import numerics_of
from src.gradients.gwbse.derivative_coupling import analytic_coupling
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.gradients.state_identity import mo_overlap, state_overlap
from src.properties.nonadiabatic import spectrum_solve
from tests import directional_difference as dd
from tests.isdf_test_grid import g1

RCN, RCH = 1.338, 1.084    # Angstrom


def triazine():
    atoms = []
    for k in range(6):
        a = np.pi / 3 * k
        el = 'N' if k % 2 == 0 else 'C'
        atoms.append(f'{el} {RCN * np.cos(a):.10f} {RCN * np.sin(a):.10f} 0.0')
        if el == 'C':
            r = RCN + RCH
            atoms.append(f'H {r * np.cos(a):.10f} {r * np.sin(a):.10f} 0.0')
    return '; '.join(atoms)


def ks(mol):
    mf = dft.RKS(mol, xc='pbe0').density_fit(auxbasis='cc-pvdz-ri')
    mf.grids.level = 5
    mf.conv_tol, mf.conv_tol_grad = 1e-13, 1e-11
    mf.kernel()
    return mf


NONDEGENERATE = (0, 3)


@pytest.fixture(scope='module')
def case():
    mol = gto.M(atom=triazine(), basis='cc-pvdz', verbose=0)
    chain = ExcitedStateChain(mol, ks, state=0, numerics=numerics_of(
        {'nroots': 6, 'auxbasis': 'cc-pvdz-ri', 'counts': g1(mol)}))
    solve = spectrum_solve(chain)
    mf0, om0, x0, y0 = solve(mol)
    assert abs(om0[2] - om0[1]) < 1e-5 < abs(om0[3] - om0[2])
    nocc = mol.nelectron // 2
    u = dd.direction(mol)

    def difference(h):
        sides = []
        for sign in (-1.0, 1.0):
            mfd, _, xd, yd = solve(dd.displaced(mol, u, sign * h))
            t = mo_overlap(mol, mf0.mo_coeff, mfd.mol, mfd.mo_coeff)
            s = state_overlap(t, nocc, x0[:, :4], y0[:, :4], xd[:, :4],
                              yd[:, :4])
            for k in NONDEGENERATE:      # the followed kets' phase
                s[:, k + 1] *= np.sign(s[k + 1, k + 1])
            sides.append(s)
        return (sides[1] - sides[0]) / (2.0 * h)

    fd = (4.0 * difference(NUCLEAR_FD_STEP)
          - difference(2.0 * NUCLEAR_FD_STEP)) / 3.0
    return chain, u, fd


@pytest.mark.parametrize('m, n, bar, flagged', [
    (0, 3, 1e-3, False), (3, 0, 1e-3, False),
    (1, 0, 1e-2, True), (2, 0, 1e-2, True)])
def test_the_coupling_follows_the_difference(case, m, n, bar, flagged):
    chain, u, fd = case
    raised = []
    with collecting(raised):
        d, diags = analytic_coupling(chain, m, n)
    ref = fd[m + 1, n + 1]
    got = dd.along(d, u)
    print(f'\nd_{m}{n} . u: analytic {got:.6e}, difference {ref:.6e}')
    assert abs(got - ref) < bar * abs(ref), (got, ref)
    assert diags['degenerate_state'] is flagged
    assert ('coupling_degenerate_state'
            in [f['flag'] for f in raised]) is flagged
