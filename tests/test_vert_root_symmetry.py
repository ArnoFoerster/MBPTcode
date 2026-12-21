"""The vert record labels every root of both spins by its point-group irrep at
R0 (`characters.symmetry_labels`, `characters.spectrum_symmetry`, the vert
record's 'root_symmetry').

A benchmark state is "the lowest root of irrep X", and the run declares it by
its index N among the roots of its spin; the index can only be read off the
amplitudes, which the record does not keep. So the vert stage records each
root's label, from the run's own mean field, which is built without symmetry:

  * a molecule built without symmetry is labelled in pyscf's abelian
    subgroup (D2h for a linear one) in its own frame; the SCF's arbitrary
    rotation within a degenerate orbital pair, and the solver's within a
    degenerate pair of roots, are undone, so every root of N2 tilted off the
    axes is pure: Sigma_u^- (Au), Delta_u (Au + B1u), Pi_g (B2g + B3g) for
    the singlets, Sigma_u^+ (B1u) first for the triplets;
  * water without symmetry gets the labels root_irreps gives on water's
    symmetric SCF; a geometry without symmetry (twisted formaldehyde)
    gets None;
  * the vert stage of the gas-phase formaldehyde run records C2v labels for
    both spins, n -> pi* (A2) the lowest singlet and triplet, every one pure.

Run: python -m pytest -q tests/test_vert_root_symmetry.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from pyscf import gto, scf, tdscf

from src.Base.numerics.constants import PURITY_FLOOR
from src.photophysics import stages
from src.properties import characters
from tests.photophysics_cases import declaration, run_at_r0

WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'


def tda(atom, symmetry, singlet, nstates=8):
    mol = gto.M(atom=atom, basis='cc-pvdz', symmetry=symmetry, verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-10
    mf.kernel()
    nocc = mol.nelectron // 2
    nvirt = mf.mo_coeff.shape[1] - nocc
    td = tdscf.TDA(mf)
    td.singlet, td.nstates, td.conv_tol = singlet, nstates, 1e-9
    td.kernel()
    X = np.stack([np.asarray(x).reshape(nocc, nvirt).ravel()
                  for x, _ in td.xy], axis=1)
    return mol, mf, nocc, np.asarray(td.e), X


def labels(mol, mf, nocc, omega, X):
    return characters.symmetry_labels(mol, mf.mo_coeff, mf.mo_energy, nocc,
                                      omega, X, np.zeros_like(X))


def test_n2_off_the_axes_has_pure_degenerate_roots():
    axis = np.array([0.1, -0.5, 0.8]) / np.linalg.norm([0.1, -0.5, 0.8])
    atom = 'N 0 0 0; N %.10f %.10f %.10f' % tuple(1.1 * axis)
    want = {True: ['Au', {'Au', 'B1u'}, {'B2g', 'B3g'}],
            False: ['B1u', {'Au', 'B1u'}, {'B2g', 'B3g'}]}
    for singlet in (True, False):
        mol, mf, nocc, omega, X = tda(atom, False, singlet)
        got = labels(mol, mf, nocc, omega, X)
        assert got['group'] == 'D2h'
        assert got['orbital_purity'] > 1 - 1e-8
        roots = got['roots']
        assert all(r['purity'] > 1 - 1e-6 for r in roots)
        irreps = [r['irrep'] for r in roots]
        assert irreps[0] == want[singlet][0]
        assert set(irreps[1:3]) == want[singlet][1]
        assert set(irreps[3:5]) == want[singlet][2]


def test_water_without_symmetry_has_the_symmetric_labels():
    for singlet in (True, False):
        mol, mf, nocc, omega, X = tda(WATER, False, singlet)
        got = labels(mol, mf, nocc, omega, X)
        smol, smf, _, somega, sX = tda(WATER, True, singlet)
        ref = characters.root_irreps(smol, smf.mo_coeff, nocc, sX,
                                     np.zeros_like(sX))
        assert got['group'] == 'C2v'
        assert np.allclose(omega, somega, rtol=0, atol=1e-7)
        assert [r['irrep'] for r in got['roots']] == [r['irrep'] for r in ref]
    mol, mf, nocc, omega, X = tda(
        'C 0 0 0; O 0 0 1.2; H 0.94 0.1 -0.6; H -0.9 -0.3 -0.5', False, True,
        nstates=2)
    assert labels(mol, mf, nocc, omega, X) is None


#: cyanogen at a Delta_u minimum of a walk (BHandHLYP BSE@GW, def2-TZVPP), a
#: few 1e-4 Angstrom off linear: pyscf finds Coov, then its C2v subgroup's
#: atom matching fails
NEARLY_LINEAR_NCCN = '''C -0.00027861758433  0.00019139973876  0.64797962025053
C  0.00044031908741 -0.00024458303680 -0.64802231386230
N  0.00012069911786 -0.00009896252652  1.85593024726803
N -0.00028240062054  0.00015214582731 -1.85588755365885'''


def test_nearly_linear_geometry_has_no_labels():
    mol = gto.M(atom=NEARLY_LINEAR_NCCN, basis='sto-3g', verbose=0)
    assert characters.symmetric_copy(mol) is None
    nocc = mol.nelectron // 2
    nmo = mol.nao
    X = np.zeros((nocc * (nmo - nocc), 1))
    assert characters.symmetry_labels(mol, np.eye(nmo), np.arange(nmo), nocc,
                                      np.zeros(1), X, X) is None
    linear = gto.M(atom='C 0 0 0.648; C 0 0 -0.648; N 0 0 1.856; '
                        'N 0 0 -1.856', basis='sto-3g', verbose=0)
    assert characters.symmetric_copy(linear).groupname == 'D2h'


def test_the_vert_record_labels_both_spins(tmp_path):
    run = run_at_r0(tmp_path, declaration('--properties', 'energies'))
    rec = stages.vertical(run)['root_symmetry']
    assert rec['group'] == 'C2v' and rec['orbital_purity'] > PURITY_FLOOR
    for spin in ('singlet', 'triplet'):
        roots = rec[spin]
        assert roots and all(r['purity'] > PURITY_FLOOR for r in roots)
        assert [r['omega'] for r in roots] == sorted(r['omega'] for r in roots)
        assert roots[0]['irrep'] == 'A2'


if __name__ == '__main__':
    import pytest
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
