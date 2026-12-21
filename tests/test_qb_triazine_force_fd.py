"""The dense quasi-boson route's force on s-triazine (D3h) against a finite
difference, PBE0/cc-pVDZ with the four-index factorization, every orbital's
quasiparticle (`QPStates('all')`), Tamm-Dancoff BSE, the modes 'A_sw' and
'full' (`QBHamiltonian`).

The couplings and the Kohn-Sham pair rule's sums are taken at the mean
field's mid-gap mu (`qp_window.mid_gap`). Triazine's frontier orbitals are
degenerate pairs (split by the XC grid alone, 1e-8 Ha); with mu = (e_HOMO +
e_LUMO) / 2 the adjoint put mu's derivative on the one member of each pair
that was the extreme eigenvalue, a derivative that depends on how the SCF
rotated the pair: the 'full' mode's force missed the difference by 4.6e-6
Ha/bohr along a pure E' displacement. Each edge of the gap is now the pair
rule's switched mean (`mid_gap`), in the forward and the backward.

The lowest singlet (root 1) and the fourth (root 4, 0.1369 Ha; roots 2 and 3
are a degenerate pair), the analytic force along the pure E' direction (the
three N atoms moving radially, +1, -1, 0) against the Richardson-extrapolated
difference of h and 2h (h = NUCLEAR_FD_STEP / 4). Measured (analytic -
difference, Ha/bohr): A_sw 3.4e-9 and 2.7e-9, full 2.8e-9 and 2.8e-9.

The mean field is converged to 1e-14 Ha and a gradient of 1e-11: the BSE
energy is not stationary in the orbitals, and the Richardson difference
multiplies an energy error by about 3000/bohr, so at 1e-12 / 1e-9 the
difference moved by up to 3e-7 Ha/bohr between machines and thread counts
(the two steps disagreeing in sign) while the analytic force stayed within
1e-8; at 1e-14 / 1e-11 the steps agree, and analytic - difference is -6.5e-9
and -7.0e-9 (A_sw roots 1, 4), -6.5e-9 and -6.8e-9 (full) on the workstation
at 2 threads.
"""
import warnings

import numpy as np
import pytest
from pyscf import dft, gto

from src.Base.declaration import Excitation, GroundState, QPStates
from src.Base.numerics.constants import NUCLEAR_FD_STEP
from src.gradients.surface import evaluate
from src.properties.excitations import SurfaceSpec, surface_of
from tests import directional_difference as dd
from tests.test_coupling_degenerate_pairs_fd import triazine
from tests.test_qp_f1_triazine_force_fd import e_prime

#: Ha/bohr: analytic - difference (measured <= 3.4e-9, 4.6e-6 before)
FORCE_TOL = 2e-8


def pbe0(mol):
    mf = dft.RKS(mol, xc='pbe0')
    mf.grids.level = 5
    mf.conv_tol, mf.conv_tol_grad = 1e-14, 1e-11
    mf.kernel()
    return mf


@pytest.mark.parametrize('root', [1, 4])
@pytest.mark.parametrize('mode', ['A_sw', 'full'])
def test_the_qb_force_is_the_derivative_along_e_prime(mode, root):
    warnings.simplefilter('ignore')
    mol = gto.M(atom=triazine(), basis='cc-pvdz', verbose=0, max_memory=20000)
    u = e_prime(mol)
    spec = SurfaceSpec(GroundState('dft', 'pbe0'), chi0='dense-qb',
                       factorization='four-index', qp_states=QPStates('all'),
                       options={'qp_mode': mode})
    surf = surface_of(spec, Excitation('singlet', root=root,
                                       kernel='bse-tda'), mol, pbe0)
    gradient, _, _ = evaluate(surf, mol)
    analytic = dd.along(np.asarray(gradient), u)
    fd = []
    for f in (0.25, 0.5):
        h = f * NUCLEAR_FD_STEP
        fd.append((float(surf.total_energy(dd.displaced(mol, u, h)))
                   - float(surf.total_energy(dd.displaced(mol, u, -h))))
                  / (2 * h))
    reference = (4.0 * fd[0] - fd[1]) / 3.0
    print(f'\n{mode} root {root}: analytic {analytic:.6e} '
          f'difference {reference:.6e}')
    assert abs(analytic - reference) < FORCE_TOL, (analytic, reference)
