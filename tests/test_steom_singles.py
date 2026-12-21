"""The Tamm-Dancoff singles matrix of STEOM-type G0W0 on the line
Hamiltonian and kernel amplitudes (`GW.steom_singles`).

Water cc-pVDZ (cc-pVDZ-RI fit), HF, RPA screening, window HOMO-2..LUMO+2:
- the action (the screened-exchange metric plus the window differences) is
  the matrix built from the line Hamiltonian and the amplitudes element by
  element, to 1e-12 Ha, for singlets and triplets, with explicit couplings
  (every RPA mode) and with grid-subspace bosons spanning the particle-hole
  space;
- factored and explicit couplings of the same bosons give the same action;
- the transposed action is A^T, and the left vectors of the Davidson on it
  are the dense ones, scaled to l . r = 1;
- the Davidson roots are the lowest eigenvalues of that matrix (1e-8 eV),
  their residuals below the tolerance, the triplet below the singlet;
- grid-subspace bosons with fewer vectors (ratio 5) move the lowest roots
  by less than 0.1 eV;
- a bad spin, and explicit couplings without Coulomb factors, are refused.

Run: python tests/test_steom_singles.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import dataclasses

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerics.constants import HARTREE_TO_EV
from src.Base.numerics.numerics import Numerics
from src.Base.pyscf.pyscf_interface import get_density_fitting_coefficients
from src.SingleReference.GW import steom_singles as ss
from src.SingleReference.GW import steom_window as sw
from src.SingleReference.GW.quasi_boson import QPqb
from src.SingleReference.LinearResponse.space_time_subspace import subspace_solution
from tests.molecules import WATER

NOCC = 5
NROOTS = 4
ROOTS = Numerics(bse={'nroots': NROOTS})


@pytest.fixture(scope='module')
def system():
    mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='cc-pvdz-ri').run(conv_tol=1e-12)
    B = get_density_fitting_coefficients(mol, mf)
    eri = np.einsum('Kpq,Krs->pqrs', B, B, optimize=True)
    F = sw.static_fock(mf, mol)
    qp = QPqb(mf.mo_energy, eri, NOCC, screening='rpa')
    P = np.arange(NOCC - 3, NOCC + 3)

    def subspace(ratio):
        spec = subspace_solution(mol, mf.mo_coeff, mf.mo_energy, NOCC, B, None,
                                 Numerics(isdf={'level': 'G2', 'subspace': {'ratio': ratio}}))
        return sw.ProjectedBosons.from_subspace(mf.mo_energy, NOCC, F, B, spec)

    lines = {'dense': sw.line_hamiltonian(sw.ProjectedBosons.from_dense(qp, F), P),
             'complete': sw.line_hamiltonian(subspace(None), P),
             'ratio5': sw.line_hamiltonian(subspace(5.0), P)}
    return dict(B=B, P=P, lines=lines)


def matrix(line, B, spin):
    """A from the equation, element by element."""
    bos = line.bosons
    no, n = bos.nocc, bos.norb
    o, v = np.arange(no), np.arange(no, n)
    H = line.H
    eri = np.einsum('Kpq,Krs->pqrs', B, B, optimize=True)
    kappa = 2.0 if spin == 'singlet' else 0.0
    A = (np.einsum('ij,ab->iajb', np.eye(no), H[no:, no:])
         - np.einsum('ab,ij->iajb', np.eye(n - no), H[:no, :no])
         + kappa * eri[:no, no:, :no, no:]
         - eri[:no, :no, no:, no:].transpose(0, 2, 1, 3))
    A = A + np.einsum('abn,inj->iajb', bos.couplings(v, v), line.amplitudes(o, o))
    A = A - np.einsum('ijn,anb->iajb', bos.couplings(o, o), line.amplitudes(v, v))
    return A.reshape(no * (n - no), -1)


def action(K):
    return np.array([K.matvec(e) for e in np.eye(K.size)]).T


@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
@pytest.mark.parametrize('label', ['dense', 'complete'])
def test_action_is_the_matrix(system, label, spin):
    line = system['lines'][label]
    K = ss.SinglesKernel(line, spin, coeff_df=system['B'])
    A = matrix(line, system['B'], spin)
    assert K.factored == (label != 'dense')
    assert np.abs(action(K) - A).max() < 1e-12
    assert np.abs(K.dense() - A).max() < 1e-12
    # the diagonal leaves out the window differences only
    assert np.abs(K.diagonal() - np.diag(A)).max() < 0.05


def test_factored_equals_explicit(system):
    line = system['lines']['ratio5']
    bos = line.bosons
    wnu = bos.couplings(np.arange(bos.norb))
    explicit = dataclasses.replace(line, bosons=sw.ProjectedBosons(
        bos.eps, bos.nocc, bos.F, bos.omega, wnu=wnu))
    a = action(ss.SinglesKernel(line, 'singlet'))
    b = action(ss.SinglesKernel(explicit, 'singlet', coeff_df=system['B']))
    assert np.abs(a - b).max() < 1e-12


@pytest.mark.parametrize('label', ['dense', 'ratio5'])
def test_left_vectors(system, label):
    line = system['lines'][label]
    K = ss.SinglesKernel(line, 'singlet', coeff_df=system['B'])
    A = K.dense()
    AT = np.array([K.rmatvec(e) for e in np.eye(K.size)]).T
    assert np.abs(AT - A.T).max() < 1e-12
    right, left = ss.left_right(K, ROOTS)
    w, vl = np.linalg.eig(A.T)
    for e, x, y in zip(right.energies, right.vectors, left):
        assert abs(np.sum(x * y) - 1.0) < 1e-12
        ref = vl[:, np.argmin(np.abs(w - e))].real
        ref = ref / (ref @ x.ravel())
        assert np.abs(y.ravel() - ref).max() < 1e-5 * np.abs(ref).max()


def test_roots_are_the_lowest_eigenvalues(system):
    line = system['lines']['dense']
    first = {}
    for spin in ('singlet', 'triplet'):
        K = ss.SinglesKernel(line, spin, coeff_df=system['B'])
        R = K.roots(ROOTS)
        w = np.sort(np.linalg.eigvals(K.dense()).real)[:NROOTS]
        assert np.abs(R.energies - w).max() * HARTREE_TO_EV < 1e-8
        assert R.converged.all() and R.residuals.max() <= ss.STEOM_SINGLES_TOL_RESIDUAL
        assert not R.record['complex']
        first[spin] = R.energies[0]
    assert first['triplet'] < first['singlet']


def test_projection_moves_roots_little(system):
    ref = ss.steom_singles(system['lines']['dense'], 'singlet', ROOTS, coeff_df=system['B'])
    sub = ss.steom_singles(system['lines']['ratio5'], 'singlet', ROOTS)
    err = np.abs(sub.energies - ref.energies).max() * HARTREE_TO_EV
    assert 0.0 < err < 0.1


def test_refusals(system):
    with pytest.raises(ValueError, match='spin'):
        ss.SinglesKernel(system['lines']['complete'], 'quintet')
    with pytest.raises(ValueError, match='coeff_df'):
        ss.SinglesKernel(system['lines']['dense'], 'singlet')


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
