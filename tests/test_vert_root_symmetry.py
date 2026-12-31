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
  * the degenerate pairs of benzene and triazine are pure after any rotation
    within the pair, and a root that is pure already keeps its label and its
    amplitudes: roots of different irreps that are only close in energy are
    not exchanged;
  * water without symmetry gets the labels root_irreps gives on water's
    symmetric SCF; a geometry without symmetry (twisted formaldehyde)
    gets None;
  * the vert stage of the gas-phase formaldehyde run records C2v labels for
    both spins, n -> pi* (A2) the lowest singlet and triplet, every one pure,
    and each root's leading orbital pair ('root_pairs').

Run: python -m pytest -q tests/test_vert_root_symmetry.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto, scf, tdscf

from src.Base.numerics.constants import PURITY_FLOOR
from src.photophysics import stages
from src.properties import characters
from tests.photophysics_cases import declaration, run_at_r0

WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'


def tda(atom, symmetry, singlet, nstates=8, basis='cc-pvdz'):
    mol = gto.M(atom=atom, basis=basis, symmetry=symmetry, verbose=0)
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


def close_roots(pairs, omega):
    """Water's labels for the roots `omega`, root n on the one pair
    (HOMO - pairs[n][0], LUMO + pairs[n][1])."""
    mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    nocc = mol.nelectron // 2
    X = np.zeros((nocc, mol.nao - nocc, len(pairs)))
    for n, (i, a) in enumerate(pairs):
        X[nocc - 1 - i, a, n] = 1.0
    X = X.reshape(-1, len(pairs))
    got = labels(mol, mf, nocc, np.asarray(omega), X)['roots']
    assert all(r['purity'] > 1 - 1e-8 for r in got)
    return [(r['irrep'], nocc - 1 - r['occ'], r['virt'] - nocc) for r in got]


@pytest.mark.parametrize('pairs', [
    [(0, 0), (1, 0), (2, 0)], [(2, 0), (0, 0), (1, 0)], [(1, 0), (2, 0), (0, 0)],
    # two B2 roots beside a B1 root
    [(2, 0), (0, 0), (1, 1)]])
def test_pure_roots_close_in_energy_keep_their_labels(pairs):
    n = len(pairs)
    apart = close_roots(pairs, 0.3 + 1e-2 * np.arange(n))
    assert len({irrep for irrep, _, _ in apart}) > 1
    assert [r[1:] for r in apart] == pairs
    assert close_roots(pairs, 0.3 + 3e-5 * np.arange(n)) == apart
    # the solver's order need not be ascending
    assert close_roots(pairs, 0.3 - 3e-5 * np.arange(n)) == apart


def test_two_roots_of_one_irrep_are_not_mixed_by_their_impurity():
    """Two B2 roots 3e-5 Ha apart, each with 1e-6 of its weight on an A1 pair:
    neither is a mixture within a degeneracy, and each keeps its own pair."""
    mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    nocc = mol.nelectron // 2
    X = np.zeros((nocc, mol.nao - nocc, 2))
    for n, (i, a) in enumerate([(2, 0), (1, 1)]):
        X[nocc - 1 - i, a, n] = np.sqrt(1 - 1e-6)
    X[nocc - 2, 0] = 1e-3 * np.array([0.6, 0.8]) / 0.8
    got = labels(mol, mf, nocc, np.array([0.3, 0.30003]), X.reshape(-1, 2))['roots']
    assert [(r['irrep'], nocc - 1 - r['occ'], r['virt'] - nocc) for r in got] == [('B2', 2, 0), ('B2', 1, 1)]
    assert all(r['weight'] > 0.999 for r in got)


@pytest.mark.parametrize('n', [3, 4], ids=['S6', 'S8'])
def test_a_group_pyscf_has_no_adapted_basis_for_has_no_labels(n):
    """S6 and S8, which pyscf would label in C3 and C4."""
    atoms = []
    for symbol, radius, height, degrees in (('He', 3.0, 1.5, 0.0), ('Ne', 5.0, 2.5, 20.0)):
        for k in range(2 * n):
            t = np.radians(degrees) + k * np.pi / n
            atoms.append((symbol, (radius * np.cos(t), radius * np.sin(t), height * (-1) ** k)))
    mol = gto.M(atom=atoms, unit='Bohr', basis='sto-3g', verbose=0)
    nocc, nmo = mol.nelectron // 2, mol.nao
    X = np.zeros((nocc * max(nmo - nocc, 1), 1))
    assert characters.symmetric_copy(mol) is None
    assert characters.symmetry_labels(mol, np.eye(nmo), np.arange(nmo), nocc, np.zeros(1), X, X) is None


def ring(radii, symbols):
    """A planar six-membered ring of `symbols` and what each carries outward."""
    out = []
    for k in range(6):
        c, s = np.cos(k * np.pi / 3), np.sin(k * np.pi / 3)
        inner, outer = symbols[k % len(symbols)]
        out.append(f'{inner} {radii[0] * c:.12f} {radii[0] * s:.12f} 0')
        if outer:
            out.append(f'{outer} {radii[1] * c:.12f} {radii[1] * s:.12f} 0')
    return '; '.join(out)


@pytest.mark.parametrize('atom, group', [
    (ring((1.39, 2.48), [('C', 'H')]), 'D2h'),
    (ring((1.34, 2.42), [('C', 'H'), ('N', None)]), 'C2v')], ids=['benzene', 'triazine'])
def test_degenerate_pairs_are_pure_whatever_the_solver_returns(atom, group):
    mol, mf, nocc, omega, X = tda(atom, False, True, nstates=12, basis='sto-3g')
    # up to a gap, so no pair is cut in two
    keep = 1 + max(n for n in range(5, 11) if omega[n + 1] - omega[n] > 1e-3)
    omega, X = omega[:keep], X[:, :keep]
    pairs = [n for n in range(keep - 1) if omega[n + 1] - omega[n] < 1e-6]
    assert pairs
    plain = labels(mol, mf, nocc, omega, X)
    assert plain['group'] == group
    for degrees in (0, 20, 70):
        a, turned = np.radians(degrees), X.copy()
        for n in pairs:
            turned[:, n] = np.cos(a) * X[:, n] + np.sin(a) * X[:, n + 1]
            turned[:, n + 1] = np.cos(a) * X[:, n + 1] - np.sin(a) * X[:, n]
        roots = labels(mol, mf, nocc, omega, turned)['roots']
        assert all(r['purity'] > 1 - 1e-6 for r in roots)
        for n in range(keep):
            if n in pairs:
                both = {roots[n]['irrep'], roots[n + 1]['irrep']}
                assert len(both) == 2
                assert both == {plain['roots'][n]['irrep'], plain['roots'][n + 1]['irrep']}
            elif n - 1 not in pairs:
                assert roots[n]['irrep'] == plain['roots'][n]['irrep']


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
    vert = stages.vertical(run)
    rec, pairs = vert['root_symmetry'], vert['root_pairs']
    assert rec['group'] == 'C2v' and rec['orbital_purity'] > PURITY_FLOOR
    for spin in ('singlet', 'triplet'):
        roots = rec[spin]
        assert roots and all(r['purity'] > PURITY_FLOOR for r in roots)
        assert [r['omega'] for r in roots] == sorted(r['omega'] for r in roots)
        assert roots[0]['irrep'] == 'A2'
        # and names each root's leading orbital pair: n -> pi*, HOMO -> LUMO
        assert [p['omega'] for p in pairs[spin]] == [r['omega'] for r in roots]
        assert (pairs[spin][0]['occ'], pairs[spin][0]['virt']) == (7, 8)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
