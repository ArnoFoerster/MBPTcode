"""The BSE in a space-time subspace against the dense pair space, on Si in a 2x2x1 mesh with the q -> 0 head, and
the matrices it projects on a 3x1x1 mesh, where q and -q differ."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf.pbc import gto, scf

from src.Base.numerics.constants import HARTREE_TO_EV
from src.Base.numerics.numerics import Numerics
from src.SingleReference.Periodic.pbc_casida import build_bse_matrices, build_static_W_all_Q
from src.SingleReference.Periodic.pbc_dlin import KPointDlinGWGammaInf
from src.SingleReference.Periodic.pbc_integrals import PBCDFIntegrals
from src.SingleReference.Periodic.pbc_riccati import SpaceTimeSubspace, local_excitons, static_screening


@pytest.fixture(scope='module')
def silicon():
    cell = gto.M(a=2.715 * (np.ones((3, 3)) - np.eye(3)), atom='Si 0 0 0; Si 1.3575 1.3575 1.3575',
                 basis='gth-dzvp', pseudo='gth-pade', verbose=0)
    mf = scf.KRHF(cell, cell.make_kpts([2, 2, 1])).density_fit()
    mf.conv_tol = 1e-11
    mf.kernel()
    return mf, KPointDlinGWGammaInf(mf, head=True)


def test_static_screening_by_inversion_is_the_spectral_one(silicon):
    d = KPointDlinGWGammaInf(silicon[0]).dfints
    for a, b in zip(static_screening(d), build_static_W_all_Q(d)):
        assert np.abs(a - b).max() < 1e-9


def test_projected_matrices_are_those_of_the_dense_problem(silicon):
    _, calc = silicon
    sub = SpaceTimeSubspace(calc.dfints, calc.start.mo_coeff, Numerics(pbc_dlin={'per_orbital': 6}).pbc_dlin)
    q = 1
    Q = sub.basis(q)
    assert np.abs(Q.conj().T @ Q - np.eye(Q.shape[1])).max() < 1e-11
    dense = build_bse_matrices(calc.dfints, q, calc.W_all, mo_energy=calc.dfints.mo_energy)
    for got, full in zip(sub.projected(q, calc.W_all, Q), dense):
        assert np.abs(got - Q.conj().T @ full @ Q).max() < 1e-11


def test_screening_and_projection_where_q_and_minus_q_differ():
    """The two checks above on Si in a minimal basis, 3x1x1, at every transfer."""
    cell = gto.M(a=2.715 * (np.ones((3, 3)) - np.eye(3)), atom='Si 0 0 0; Si 1.3575 1.3575 1.3575',
                 basis='gth-szv', pseudo='gth-pade', verbose=0)
    mf = scf.KRHF(cell, cell.make_kpts([3, 1, 1])).density_fit()
    mf.conv_tol = 1e-11
    mf.kernel()
    calc = KPointDlinGWGammaInf(mf)
    d = calc.dfints
    for a, b in zip(static_screening(d), build_static_W_all_Q(d)):
        assert np.abs(a - b).max() < 1e-9
    sub = SpaceTimeSubspace(d, calc.start.mo_coeff, Numerics(pbc_dlin={'per_orbital': 3}).pbc_dlin)
    rng = np.random.default_rng(3)
    for q in range(3):
        # Hermitian to the accuracy of the integrals; the projection keeps the Hermitian part
        dense = build_bse_matrices(d, q, calc.W_all, mo_energy=d.mo_energy)
        assert max(np.abs(m - m.conj().T).max() for m in dense) < cell.precision
        dense = [0.5 * (m + m.conj().T) for m in dense]
        n = len(dense[0])
        Q = np.linalg.qr(rng.standard_normal((n, n // 2)) + 1j * rng.standard_normal((n, n // 2)))[0]
        for got, full in zip(sub.projected(q, calc.W_all, Q), dense):
            assert np.abs(got - Q.conj().T @ full @ Q).max() < 1e-12         # elements of order 1, 48 pairs


def test_a_complete_subspace_is_exact(silicon):
    """Any orthonormal basis of the whole pair space gives the dense excitons."""
    _, calc = silicon
    sub = SpaceTimeSubspace(calc.dfints, calc.start.mo_coeff, Numerics(pbc_dlin={'per_orbital': 6}).pbc_dlin)
    q = 2
    n = len(calc.excitons[q][0])
    rng = np.random.default_rng(3)
    Q = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
    Omega = local_excitons(*sub.projected(q, calc.W_all, Q))[0]
    assert np.abs(np.sort(Omega) - np.sort(calc.excitons[q][0])).max() < 1e-10


def test_partly_filled_levels_have_no_subspace():
    """The pair layout counts every orbital above 1e-8 as full."""
    cell = gto.M(a=2.715 * (np.ones((3, 3)) - np.eye(3)), atom='Si 0 0 0; Si 1.3575 1.3575 1.3575',
                 basis='gth-szv', pseudo='gth-pade', verbose=0)
    mf = scf.KRHF(cell, cell.make_kpts([2, 1, 1])).density_fit()
    mf.kernel()
    d, settings = PBCDFIntegrals.from_scf(cell, mf), Numerics(pbc_dlin={'per_orbital': 3}).pbc_dlin
    SpaceTimeSubspace(d, mf.mo_coeff, settings)
    occ = d.mo_occ.copy()
    occ[0, d.nocc[0] - 1:d.nocc[0] + 1] = 1.9, 0.1
    smeared = PBCDFIntegrals(d.L, d.kconserv_pair, d.mo_energy, occ, d.kpts, cell=cell)
    with pytest.raises(ValueError, match='closed-shell insulator'):
        SpaceTimeSubspace(smeared, mf.mo_coeff, settings)


def test_quasiparticles_converge_with_the_subspace(silicon):
    mf, calc = silicon

    def frontier(c):
        F = c.static_fock()
        return np.array([c.qp_energies(k, F[k], 2, 2, n_solve=1)[1] for k in range(c.dfints.nkpts)])

    want = frontier(calc)
    error = []
    for per_orbital in (4, 8, 12):
        small = KPointDlinGWGammaInf(mf, head=True, numerics=Numerics(pbc_dlin={'per_orbital': per_orbital}))
        error.append(1e3 * HARTREE_TO_EV * np.abs(frontier(small) - want).max())
        print(f'{per_orbital} per orbital: {[len(e[0]) for e in small.excitons]} of {len(calc.excitons[0][0])} states, '
              f'largest QP error {error[-1]:.3f} meV')
    assert error[0] > error[1] > error[2]
    assert error[-1] < 1.0


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-s']))
