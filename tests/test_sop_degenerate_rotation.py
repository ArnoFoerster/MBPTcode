"""The pole model's placement does not depend on how the mean field rotates
degenerate orbitals into each other.

Each orbital's poles are placed by a vector fit to its W_c columns
(pm|W_c|pm), one per orbital m (`sum_over_poles.sop_from_wc`). A rotation of a
degenerate pair (m, n) mixes those two columns with cross terms, which is no
orthogonal map of the columns, so a fit to them one by one (or to every eighth,
the former stride) depends on the basis the SCF happens to hand over: on
s-triazine (PBE0/cc-pVDZ) a 45-degree turn of one e-pair moved S1 by 1.4e-7 Ha
and another pair's correction by 1.8e-6 Ha. The columns of each degenerate
block are summed before the fit (`degenerate_column_sums`, SOP_FIT_BLOCK_TOL),
which the rotation leaves unchanged; the amplitudes are still fitted to every
column, where the sum over the block is invariant anyway.

NH3 at exact C3v, PBE0/cc-pVDZ, the SOP chain in its production quasiparticle
mode (A_sw, mode B): the same mean field with one degenerate pair of the
quasiparticle set turned by 45 degrees gives the same S1 and T1, and the same
eigenvalues of every degenerate block of diag(eps_qp) + h, the matrix the BSE
reads. The diagonal elements of a coupled pair are not invariant (the element
between the two moves with them) and are not asserted. The diagonal scheme (D)
has no such coupling: the same turn gives the same correction to every orbital,
the members of each pair keep one correction (the block mean), and S1 is the
same.

Run: python -m pytest tests/test_sop_degenerate_rotation.py
"""
import copy
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import dft, gto

from src.Base.numerics.constants import QP_ROOT_TOL, SOP_FIT_BLOCK_TOL
from src.Base.numerics.numerics import numerics_of
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.SingleReference.GW.sum_over_poles import degenerate_column_sums
from tests.isdf_test_grid import g1

#: Ha. The quasiparticle roots converge to QP_ROOT_TOL; the rotated SCF
#: carries the same density, so what is left is the root solve's own.
ROTATION_TOL = 10 * QP_ROOT_TOL
#: Ha. The eigenvalues of a coupled degenerate block (measured: 3e-9 after a
#: turn of up to 60 degrees) and the excitation energies of the quasiparticle
#: Hamiltonian (5e-10).
BLOCK_TOL = 1e-8
EXCITATION_TOL = 1e-9
#: the quasiparticle schemes: the production Hamiltonian and the diagonal one
SCHEMES = {'A_sw': {}, 'D': {'qp_hamiltonian': False, 'qp_switch': None}}


def ammonia():
    """NH3 at exact C3v (N-H 1.012 Angstrom, H-N-H about 106.7 degrees)."""
    atoms = ['N 0.0 0.0 0.1173']
    for k in range(3):
        a = 2.0 * np.pi / 3.0 * k
        atoms.append(f'H {0.9377 * np.cos(a):.12f} {0.9377 * np.sin(a):.12f} '
                     f'-0.2738')
    return '; '.join(atoms)


def ks(mol):
    mf = dft.RKS(mol, xc='pbe0').density_fit(auxbasis='cc-pvdz-ri')
    mf.grids.level = 5
    mf.conv_tol, mf.conv_tol_grad = 1e-13, 1e-11
    mf.kernel()
    return mf


def turned(mf, p, q):
    """`mf` with orbitals p and q rotated into each other by 45 degrees."""
    out = copy.copy(mf)
    c = np.array(mf.mo_coeff, float)
    a, b = c[:, p].copy(), c[:, q].copy()
    c[:, p], c[:, q] = (a + b) / np.sqrt(2.0), (b - a) / np.sqrt(2.0)
    out.mo_coeff = c
    return out


def forward(mol, mf, scheme, spin='singlet'):
    """({orbital: correction of the set}, lowest excitation). Under the
    quasiparticle Hamiltonian a degenerate block's corrections are its
    block's eigenvalues, the invariant objects."""
    chain = ExcitedStateChain(mol, lambda m: mf, spin=spin, state=0,
                              numerics=numerics_of(
        {'nroots': 3, 'auxbasis': 'cc-pvdz-ri', 'counts': g1(mol),
         **SCHEMES[scheme]}))
    shared = chain.shared_forward(mol, mf)
    eps_qp = (shared.eps_qp if shared.qp_h is None
              else shared.qp_h.block_energies(shared.eps_qp, shared.eps))
    qp_set = [int(p) for p in chain.resolved.qp_set]
    corrections = {p: float(eps_qp[p] - shared.eps[p]) for p in qp_set}
    return corrections, float(chain.excitation(mol))


def build_case(scheme):
    warnings.simplefilter('ignore')
    mol = gto.M(atom=ammonia(), basis='cc-pvdz', verbose=0)
    mf = ks(mol)
    corrections, s1 = forward(mol, mf, scheme)
    e = mf.mo_energy
    pairs = [(p, p + 1) for p in sorted(corrections)
             if p + 1 in corrections and abs(e[p + 1] - e[p]) < SOP_FIT_BLOCK_TOL]
    assert pairs, 'no degenerate pair in the quasiparticle set'
    return mol, mf, corrections, s1, pairs


@pytest.fixture(scope='module', params=sorted(SCHEMES))
def case(request):
    return request.param, build_case(request.param)


@pytest.fixture(scope='module')
def case_d():
    return build_case('D')


def test_the_column_sums_are_invariant_under_a_degenerate_rotation():
    rng = np.random.default_rng(7)
    eps = np.array([-1.0, -0.5, -0.5, 0.2, 0.7, 0.7])
    b = rng.normal(size=(6, 5, 4))          # (orbital m, frequency, aux)
    wc = np.einsum('mfa,mfa->fm', b, b)
    c, s = np.cos(0.3), np.sin(0.3)
    r = b.copy()
    for m, n in ((1, 2), (4, 5)):
        r[m], r[n] = c * b[m] + s * b[n], c * b[n] - s * b[m]
    turned_wc = np.einsum('mfa,mfa->fm', r, r)
    assert not np.allclose(turned_wc, wc)
    assert degenerate_column_sums(wc, eps).shape == (5, 4)
    assert np.allclose(degenerate_column_sums(turned_wc, eps),
                       degenerate_column_sums(wc, eps), rtol=0, atol=1e-12)


def test_a_turned_pair_changes_no_correction_and_not_s1(case):
    scheme, (mol, mf, corrections, s1, pairs) = case
    p, q = pairs[0]
    got, s1_turned = forward(mol, turned(mf, p, q), scheme)
    tol = ROTATION_TOL if scheme == 'D' else BLOCK_TOL
    assert set(got) == set(corrections)
    for r in corrections:
        assert abs(got[r] - corrections[r]) < tol, (r, got[r], corrections[r])
    assert abs(s1_turned - s1) < (ROTATION_TOL if scheme == 'D'
                                  else EXCITATION_TOL)


def test_a_turned_pair_changes_no_triplet_energy_under_the_hamiltonian():
    mol, mf, _, _, pairs = build_case('A_sw')
    p, q = pairs[0]
    t1 = forward(mol, mf, 'A_sw', 'triplet')[1]
    t1_turned = forward(mol, turned(mf, p, q), 'A_sw', 'triplet')[1]
    assert abs(t1_turned - t1) < EXCITATION_TOL


def test_the_members_of_a_pair_keep_one_correction_in_the_diagonal_scheme(case_d):
    _, _, corrections, _, pairs = case_d
    for p, q in pairs:
        assert abs(corrections[p] - corrections[q]) < ROTATION_TOL, (p, q)
