"""F1's force on s-triazine (D3h) against a finite difference, PBE0/cc-pVDZ,
six roots, the test ISDF grid, the quasiparticle Hamiltonian on the window at
the cut in mode B without the switch, the Kohn-Sham pair rule on.

Every frontier orbital of triazine is in a degenerate pair (the HOMO pair 19 /
20 and the LUMO pair 21 / 22, split by the XC grid alone, 1e-8 Ha). The window's
elements and the pair rule's sums are taken at the mean field's mid-gap mu,
and with mu = (e_HOMO + e_LUMO) / 2 the adjoint put mu's derivative on the
one member of the pair that was the extreme eigenvalue, a derivative that
depends on how the SCF rotated the pair: F1's force missed the difference by
3.3e-6 Ha/bohr (both roots) along a pure E' displacement, against 1.8e-9 for
the scheme without the window's off-diagonal elements. Each edge of the gap is
now the pair rule's switched mean of the orbitals tied to it
(`qp_window.mid_gap`), and the force is its exact derivative.

The analytic force of roots 0 and 3 (the non-degenerate roots) along the pure
E' direction (the three N atoms moving radially, +1, -1, 0) against the
Richardson-extrapolated difference of h and 2h (h = NUCLEAR_FD_STEP / 4), at
the symmetric geometry and at 0.05 bohr along the same E' coordinate, where
the pairs' Kohn-Sham gaps are about 3e-3 and 4e-3 Ha, on the middle of the
pair rule's smoothstep (QP_KS_BLOCK_SWITCH). Measured (analytic - difference,
Ha/bohr): symmetric 2.0e-8 (root 0) and 1.1e-9 (root 3); at 0.05 bohr 1.1e-9
and 6.4e-9. Root 0 at the symmetric geometry sits at the same 2e-8 floor of
the grid and the difference that the scheme without the off-diagonal elements
shows there (1.6e-8).
"""
import warnings

import numpy as np
import pytest
from pyscf import gto

from src.Base.numerics.constants import (NUCLEAR_FD_STEP, QP_KS_BLOCK_SWITCH,
                                         QP_OFFDIAGONAL_CUT)
from src.Base.numerics.numerics import numerics_of
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.properties.nonadiabatic import spectrum_solve
from tests import directional_difference as dd
from tests.isdf_test_grid import g1
from tests.test_coupling_degenerate_pairs_fd import ks, triazine

#: Ha/bohr: analytic - difference (measured <= 2.0e-8, 3.3e-6 before)
FORCE_TOL = 5e-8
#: bohr: displacement along the E' coordinate, to the pairs' mid-switch gaps
OFFSETS = (0.0, 0.05)
ROOTS = (0, 3)


def e_prime(mol):
    """The three N atoms moving radially by (+1, -1, 0), a unit vector."""
    xyz = mol.atom_coords()
    centre = xyz.mean(axis=0)
    u = np.zeros_like(xyz)
    k = 0
    for i in range(mol.natm):
        if mol.atom_symbol(i) == 'N':
            r = xyz[i] - centre
            u[i] = (1.0, -1.0, 0.0)[k] * r / np.linalg.norm(r)
            k += 1
    return u / np.linalg.norm(u)


@pytest.mark.parametrize('offset', OFFSETS)
def test_the_f1_force_is_the_derivative_along_e_prime(offset):
    warnings.simplefilter('ignore')
    mol = gto.M(atom=triazine(), basis='cc-pvdz', verbose=0)
    u = e_prime(mol)
    mol = dd.displaced(mol, u, offset)
    numerics = numerics_of({'nroots': 6, 'auxbasis': 'cc-pvdz-ri',
                            'counts': g1(mol), 'qp_hamiltonian': True,
                            'qp_switch': None,
                            'qp_offdiagonal': QP_OFFDIAGONAL_CUT})
    chain = ExcitedStateChain(mol, ks, spin='singlet', state=0,
                              numerics=numerics)
    mol_, mf = chain.mean_field(mol, None)
    eps = np.asarray(mf.mo_energy)
    gaps = (eps[20] - eps[19], eps[22] - eps[21])
    if offset == 0.0:
        assert max(gaps) < 1e-6, gaps
    else:                  # on the smoothstep of the pair rule
        d1, d2 = QP_KS_BLOCK_SWITCH
        assert all(d1 < g < d2 for g in gaps), gaps
    shared, solution = chain.follower.forward(mol_, mf)
    analytic = {}
    for i, n in enumerate(ROOTS):
        g, _ = chain.reverse.root_gradient(
            shared, solution, n, release_tape=(i == len(ROOTS) - 1))
        analytic[n] = dd.along(g, u)
    solve = spectrum_solve(chain)
    fd = []
    for f in (0.25, 0.5):
        h = f * NUCLEAR_FD_STEP
        fd.append((np.asarray(solve(dd.displaced(mol, u, h))[1])
                   - np.asarray(solve(dd.displaced(mol, u, -h))[1])) / (2 * h))
    for n in ROOTS:
        reference = (4.0 * fd[0][n] - fd[1][n]) / 3.0
        print(f'\noffset {offset} root {n}: analytic {analytic[n]:.6e} '
              f'difference {reference:.6e}')
        assert abs(analytic[n] - reference) < FORCE_TOL, (
            offset, n, analytic[n], reference)
