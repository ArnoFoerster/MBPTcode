"""Orbitals localized on adsorbate and surface at every k-point
(`src.fragments.kpoint_localization`).

* The eigenvectors of the population matrix maximize the two-fragment
  Pipek-Mezey functional: no random unitary, and no rotation from the
  solution, does better (complex Hermitian matrices, no mean field).
* One k-point is the molecule: the fragment subspaces are those of the
  iterative molecular localization.
* A 1x1x3 mesh is the Gamma point of the threefold supercell. Three points,
  since on a mesh where every k equals -k an error in the sign of k is
  invisible.
* Occupied and virtual populations pair as n and 1 - n; all bands together
  give a projector; the subspaces ignore rotations of the input orbitals.
* A linearly dependent basis with fewer orbitals than atomic orbitals gives
  the populations of the independent one.
* What cannot be split is refused.

Run: python tests/test_kpoint_localization.py, or under pytest.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto, scf
from pyscf.pbc import dft as pbcdft
from pyscf.pbc import gto as pbcgto
from pyscf.pbc import scf as pbcscf
from pyscf.pbc import tools
from scipy.linalg import block_diag

from src.fragments.kpoint_localization import (ORDERS, KPointFragmentOrbitals,
                                               population_matrix, split_space)
from src.fragments.localization import FragmentOrbitals, fragment_ao_indices

NK = 3


def _unitary(rng, n):
    return np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))[0]


def _functional(m):
    q = np.diag(m).real
    return float(np.sum(q**2 + (1 - q)**2))


def _projector(c):
    return c @ c.conj().T


@pytest.fixture(scope='module')
def chain():
    """H2 above a He chain along z, LDA, GTH-DZVP, 1x1x3 mesh. The H2 is
    tilted and off the He, so the cell has no inversion."""
    cell = pbcgto.M(a=np.diag([5.0, 5.0, 3.0]), unit='A',
                    atom='H 0 0 0.2; H 0.2 0 0.9; He 2.0 0.1 0; He 2.1 0 1.5',
                    basis='gth-dzvp', pseudo='gth-pade', mesh=[45, 45, 27],
                    precision=1e-10, verbose=0)
    kpts = cell.make_kpts([1, 1, NK])
    mf = pbcdft.KRKS(cell, kpts)
    mf.xc = 'lda,vwn'
    mf.conv_tol = 1e-12
    mf.kernel()
    assert mf.converged
    return mf


@pytest.fixture(scope='module')
def split(chain):
    return KPointFragmentOrbitals.from_mf(chain, [[0, 1], [2, 3]], floor=0.5)


def test_eigenvectors_maximize_the_functional():
    rng = np.random.default_rng(1)
    n = 7
    u = _unitary(rng, n)
    m = (u * rng.uniform(size=n)) @ u.conj().T
    best = split_space(m)
    top = _functional(best.rotation.conj().T @ m @ best.rotation)
    for _ in range(200):
        v = _unitary(rng, n)
        assert _functional(v.conj().T @ m @ v) <= top + 1e-12
        x = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        w, y = np.linalg.eigh(x + x.conj().T)
        near = best.rotation @ (y * np.exp(1e-2j * w)) @ y.conj().T
        assert _functional(near.conj().T @ m @ near) <= top + 1e-12


def test_one_kpoint_is_the_molecule():
    mol = gto.M(atom='O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587; '
                     'F 0 0 3.4; H 0 0 4.32', basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    ref = FragmentOrbitals.from_mf(mf, [[0, 1, 2], [3, 4]])
    s = mol.intor_symmetric('int1e_ovlp')
    ao_a = fragment_ao_indices(mol, ref.fragments)[0]
    got = KPointFragmentOrbitals.from_orbitals([s], [mf.mo_coeff], ao_a, ref.nocc)
    for space, (c, labels) in enumerate(((ref.c_occ, ref.occ_labels),
                                         (ref.c_vir, ref.vir_labels))):
        for fragment in (0, 1):
            np.testing.assert_allclose(
                _projector(got.orbitals(0, space, fragment)),
                _projector(c[:, labels == fragment]), atol=1e-7)


def test_mesh_is_the_supercell(chain, split):
    supercell = tools.super_cell(chain.cell, [1, 1, NK])
    mf = pbcdft.KRKS(supercell, np.zeros((1, 3)))
    mf.xc = 'lda,vwn'
    mf.conv_tol = 1e-12
    mf.kernel()
    assert abs(mf.e_tot / NK - chain.e_tot) < 1e-8
    natm = chain.cell.natm
    fragments = [[a + natm * r for r in range(NK) for a in atoms]
                 for atoms in ([0, 1], [2, 3])]
    folded = KPointFragmentOrbitals.from_mf(mf, fragments, floor=0.5)
    for space in (0, 1):
        want = np.sort(folded.spaces[0][space].populations)
        got = np.sort(np.concatenate([at_k[space].populations
                                      for at_k in split.spaces]))
        np.testing.assert_allclose(got, want, atol=1e-6)
    np.testing.assert_array_equal(split.counts().sum(axis=0), folded.counts()[0])


def test_occupied_and_virtual_populations_pair(chain, split):
    nao_a = len(fragment_ao_indices(chain.cell, [[0, 1], [2, 3]])[0])
    for at_k in split.spaces:
        occ, vir = (sp.populations for sp in at_k)
        assert occ.sum() + vir.sum() == pytest.approx(nao_a, abs=1e-9)
        for n in occ:
            assert np.abs(vir - (1 - n)).min() < 1e-9
    assert np.all(split.counts()[:, :, 0].sum(axis=1) == nao_a)


@pytest.mark.parametrize('order', ORDERS)
def test_all_bands_give_a_projector(chain, order):
    ao_a = fragment_ao_indices(chain.cell, [[0, 1], [2, 3]])[0]
    ao_s = np.setdiff1d(np.arange(chain.cell.nao), ao_a)
    s = chain.get_ovlp()
    bands = KPointFragmentOrbitals.from_mf(chain, [[0, 1], [2, 3]], 'all', order)
    for k, (sp,) in enumerate(bands.spaces):
        assert sp.n_a == len(ao_a)
        np.testing.assert_allclose(sp.populations, np.arange(len(s[k])) < sp.n_a,
                                   atol=1e-9)
        c_a, c_s = bands.orbitals(k, 0, 0), bands.orbitals(k, 0, 1)
        if order == 'adsorbate_first':
            assert np.abs(c_a[ao_s]).max() < 1e-9
        if order == 'surface_first':
            assert np.abs(c_s[ao_a]).max() < 1e-9


def test_blocks_reassemble_the_operator(chain, split):
    for k, eps in enumerate(chain.mo_energy):
        h = np.diag(eps).astype(complex)
        sets = [(space, f) for space in (0, 1) for f in (0, 1)]
        whole = np.block([[split.block(k, h, a, b) for b in sets] for a in sets])
        np.testing.assert_allclose(np.linalg.eigvalsh(whole), np.sort(eps),
                                   atol=1e-9)


def test_subspaces_ignore_rotations_of_the_input(chain, split):
    rng = np.random.default_rng(2)
    ao_a = fragment_ao_indices(chain.cell, [[0, 1], [2, 3]])[0]
    nocc = len(split.spaces[0][0].populations)
    turned = []
    for c in chain.mo_coeff:
        turned.append(np.hstack([c[:, :nocc] @ _unitary(rng, nocc),
                                 c[:, nocc:] @ _unitary(rng, c.shape[1] - nocc)]))
    again = KPointFragmentOrbitals.from_orbitals(chain.get_ovlp(), turned, ao_a,
                                                 nocc, floor=0.5)
    for k in range(NK):
        for space in (0, 1):
            for f in (0, 1):
                np.testing.assert_allclose(
                    _projector(again.orbitals(k, space, f)),
                    _projector(split.orbitals(k, space, f)), atol=1e-8)


def test_what_cannot_be_split_is_refused(chain, monkeypatch):
    with pytest.raises(ValueError, match='two fragments'):
        KPointFragmentOrbitals.from_mf(chain, [[0], [1], [2, 3]])
    # the two atoms of H2 share every orbital
    with pytest.raises(ValueError, match='of its population on the adsorbate'):
        KPointFragmentOrbitals.from_mf(chain, [[0], [1, 2, 3]])
    occ = [np.array(o, float) for o in chain.mo_occ]
    occ[1][2:4] = 1.4, 0.6
    monkeypatch.setattr(chain, 'mo_occ', occ)
    with pytest.raises(ValueError, match='fractional occupations'):
        KPointFragmentOrbitals.from_mf(chain, [[0, 1], [2, 3]])
    KPointFragmentOrbitals.from_mf(chain, [[0, 1], [2, 3]], 'all')


def test_an_orbital_that_changes_sides_is_refused():
    s = [np.eye(4)] * 2
    c = [np.eye(4), np.eye(4)[:, [2, 1, 0, 3]]]    # A = AOs 0, 1; one occupied
    with pytest.raises(ValueError, match='at k-point 1'):
        KPointFragmentOrbitals.from_orbitals(s, c, np.array([0, 1]), nocc=1)
    KPointFragmentOrbitals.from_orbitals(s, c, np.array([0, 1]))


def test_a_surface_that_loses_virtual_orbitals_is_split():
    """The count of the adsorbate's orbitals must not change with k; that of
    the surface may, where the mean field dropped linear combinations."""
    s = [np.eye(4)] * 2
    c = [np.eye(4)[:, [0, 2, 1, 3]], np.eye(4)[:, [0, 2, 1]]]   # A = AOs 0, 1
    got = KPointFragmentOrbitals.from_orbitals(s, c, np.array([0, 1]), nocc=2)
    np.testing.assert_array_equal(got.counts(), [[[1, 1], [1, 1]],
                                                 [[1, 1], [1, 0]]])


def _dependent_basis(on_a):
    """Four functions, two on each fragment, and a fifth atomic orbital that is
    a combination of the two of A (`on_a`) or of S. The overlap has one zero
    eigenvalue, put at -1e-13 as rounding may leave it.

    Returns the independent basis (s, c), the dependent one (s, c, ao_a) and
    `b`, `q`: its atomic orbitals and the four orbitals in an orthonormal basis.
    """
    rng = np.random.default_rng(3)
    root = np.eye(4) + 0.2 * (rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    q = _unitary(rng, 4)
    pair = [0, 1] if on_a else [2, 3]
    extra = np.zeros(4, complex)
    extra[pair] = 0.6, 0.5 - 0.4j
    b = root @ np.column_stack([np.eye(4), extra])
    null = np.append(extra, -1.0) / np.linalg.norm(np.append(extra, -1.0))
    s = b.conj().T @ b - 1e-13 * np.outer(null, null.conj())
    c = np.linalg.pinv(b) @ q
    assert np.linalg.eigvalsh(s)[0] < 0 and c.shape == (5, 4)
    np.testing.assert_allclose(c.conj().T @ s @ c, np.eye(4), atol=1e-12)
    ao_a = np.array([0, 1, 4] if on_a else [0, 1])
    return (root.conj().T @ root, np.linalg.solve(root, q)), (s, c, ao_a), b, q


def test_symmetric_populations_in_a_linearly_dependent_basis():
    """S^1/2 C = W^H Q with W = U V^H of the singular value decomposition
    B = U s V^H: a reference that takes no root of a small number."""
    for on_a in (True, False):
        _, (s, c, ao_a), b, q = _dependent_basis(on_a)
        u, _, vh = np.linalg.svd(b, full_matrices=False)
        x = ((u @ vh).conj().T @ q)[ao_a]
        np.testing.assert_allclose(population_matrix(s, c, ao_a),
                                   x.conj().T @ x, atol=1e-10)


def test_fragment_spans_in_a_linearly_dependent_basis():
    """The fifth atomic orbital adds nothing to its fragment's span, so the
    populations are those of the independent basis."""
    for on_a in (True, False):
        (s0, c0), (s, c, ao_a), _, _ = _dependent_basis(on_a)
        for order in ('adsorbate_first', 'surface_first'):
            np.testing.assert_allclose(
                population_matrix(s, c, ao_a, order),
                population_matrix(s0, c0, np.array([0, 1]), order), atol=1e-10)


def test_a_negative_overlap_is_refused():
    s = np.diag([-1e-3, 1.0, -1e-3, 1.0])
    for order in ORDERS:
        with pytest.raises(ValueError, match='lowest eigenvalue'):
            population_matrix(s, np.eye(4), np.array([0, 1]), order)


def test_a_generalized_mean_field_is_refused(chain):
    """Its 2 nao rows would put the adsorbate's beta orbitals on the surface."""
    mf = pbcscf.KGHF(chain.cell, chain.kpts)
    mf.mo_coeff = [block_diag(c, c) for c in chain.mo_coeff]
    with pytest.raises(ValueError, match='restricted'):
        KPointFragmentOrbitals.from_mf(mf, [[0, 1], [2, 3]], 'all')


def test_unknown_choices_are_refused(chain):
    with pytest.raises(ValueError, match='order must be'):
        population_matrix(np.eye(2), np.eye(2), np.array([0]), 'both')
    with pytest.raises(ValueError, match='spaces must be'):
        KPointFragmentOrbitals.from_mf(chain, [[0, 1], [2, 3]], 'occupied')


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-v']))
