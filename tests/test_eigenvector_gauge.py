"""The eigenvector gauge of the shared eigensolver and the serial paths beside it.

`eigenvector_gauge` makes the eigenvectors a function of the eigenspaces, so
two solvers (LAPACK on one rank, ELPA over several) hand the same vectors to
what follows up to rounding. Its checks: a sign flip of any column is undone
bit for bit; a rotation inside a degenerate subspace is undone to rounding;
a vector whose two largest components tie in size takes its sign from the
first. Beside it, the serial paths the shared solver falls back to stay the
old arithmetic bit for bit: the metric factor's eigen-replacement from an
eigensystem (`_eig_factor`) is pyscf's `_eig_decompose` given the same one,
the SCF's generalized eigensolve off a genuine communicator is pyscf's
`hf.eig`, and `metric_eigenpairs` off one is LAPACK's dsyevr on the metric.
The solve over real ranks: tests/test_elpa_eigh_mpi.py.
"""
import sys
import types

import numpy as np
import scipy.linalg
from pyscf import gto
from pyscf.df import addons
from pyscf.df.incore import _eig_decompose
from pyscf import scf
from pyscf.scf import hf

from src.Base.factorization import distributed_df
from src.Base.factorization.distributed_df import (_eig_factor, _shared_eigh,
                                                   _shared_generalized_eigh)
from src.Base.factorization.separable_ri import metric_eigenpairs
from src.Base.numerics.numerics import Numerics
from src.Base.utils.linear_algebra import diagonalization
from src.Base.utils.linear_algebra.diagonalization import (_elpa_block,
                                                           _elpa_grid_edge,
                                                           elpa_eigh,
                                                           elpa_ranks,
                                                           eigenvector_gauge)

WATER = 'O 0 0 0.117; H 0 0.755 -0.471; H 0 -0.755 -0.471'


def _symmetric(w, seed):
    """A symmetric matrix with eigenvalues w and a random eigenbasis."""
    rng = np.random.default_rng(seed)
    Q = np.linalg.qr(rng.standard_normal((len(w), len(w))))[0]
    return (Q * w) @ Q.T


def test_sign_flips_are_undone_bit_for_bit():
    w, Z = np.linalg.eigh(_symmetric(np.linspace(1, 3, 40), 1))
    flipped = Z * np.where(np.arange(40) % 3 == 0, -1.0, 1.0)
    assert np.array_equal(eigenvector_gauge(w, Z.copy()),
                          eigenvector_gauge(w, flipped))


def test_degenerate_subspace_is_fixed_by_its_projector():
    w0 = np.r_[np.linspace(1, 2, 10), [2.5] * 3, np.linspace(3, 4, 10)]
    w, Z = np.linalg.eigh(_symmetric(w0, 2))
    R = np.linalg.qr(np.random.default_rng(3).standard_normal((3, 3)))[0]
    turned = Z.copy()
    turned[:, 10:13] = Z[:, 10:13] @ R
    a, b = eigenvector_gauge(w, Z.copy()), eigenvector_gauge(w, turned)
    assert np.abs(a - b).max() < 1e-12
    assert np.abs(a.T @ a - np.eye(len(w))).max() < 1e-12


def test_tied_largest_components_take_the_first():
    z = np.array([[0.6], [-0.6], [0.2], [np.sqrt(1 - 0.76)]])
    out = eigenvector_gauge(np.array([1.0]), -z.copy())
    assert np.array_equal(out, z)


def test_eig_factor_is_pyscfs_given_the_same_eigensystem():
    mol = gto.M(atom=WATER, basis='aug-cc-pvdz', verbose=0)
    j2c = addons.make_auxmol(mol, 'aug-cc-pvdz-jkfit').intor('int2c2e',
                                                             hermi=1)
    w, v = scipy.linalg.eigh(j2c)
    assert np.array_equal(_eig_factor(w, v), _eig_decompose(mol, j2c))


def test_serial_paths_without_a_genuine_communicator():
    mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)
    h, s = hf.get_hcore(mol), mol.intor('int1e_ovlp')
    assert _shared_generalized_eigh(h, s, None) is None
    assert elpa_eigh(h, None, replicated=True) is None
    assert not elpa_ranks(5000, None)
    auxmol = addons.make_auxmol(mol, 'cc-pvdz-jkfit')
    w, Z, dressed = metric_eigenpairs(auxmol, comm=None)
    V = np.asfortranarray(auxmol.intor('int2c2e', aosym='s1'))
    w0, Z0 = scipy.linalg.eigh(V, lower=True, overwrite_a=True,
                               check_finite=False, driver='evr')
    assert np.array_equal(w, w0) and np.array_equal(Z, Z0) and not dressed


def test_every_process_row_and_column_holds_a_block():
    for n in (41, 118, 400, 1297, 4810):
        for size in (2, 3, 4, 8, 32, 64):
            pc = int(np.floor(np.sqrt(size)))
            while size % pc:
                pc -= 1
            nb = _elpa_block(n, size)
            assert n // nb >= max(pc, size // pc)
            assert nb == 64 or n < 64 * max(pc, size // pc)


def test_fewer_rows_than_the_grid_side_stay_serial(monkeypatch):
    """n below the grid's larger side leaves a process row empty even at block
    edge 1: `elpa_ranks` says serial before any MPI call."""
    class Eight:                    # a communicator of 8 ranks, taken as genuine
        def Get_size(self):
            return 8
    monkeypatch.setattr(diagonalization, 'shares_eigensolves', lambda comm: True)
    assert _elpa_grid_edge(8) == 4 and _elpa_block(3, 8) == 0
    assert not elpa_ranks(3, Eight(), Numerics(layout={'shared_eigensolve_min': 1}))


def _orthogonalizer(s, cut=1e-6):
    """pyscf 2.13's x (`check_linear_dependency`): x^T s x = 1 over the
    overlap's eigenvectors above `cut`."""
    e, v = scipy.linalg.eigh(s)
    keep = e > cut
    return v[:, keep] / np.sqrt(e[keep])


def test_installed_solve_takes_both_pyscf_call_shapes(monkeypatch):
    """The `_eigh` `_shared_eigh` installs takes pyscf 2.12's (h, s) and
    2.13's (h, s, overwrite, x): with x it solves x^T h x and returns c = x Z
    (fewer orbitals than functions where x drops a direction), without it the
    Cholesky form; where ELPA declines, the class's own `_eigh`, the same
    bits. A stand-in for ELPA's solve keeps it off MPI."""
    mol = gto.M(atom=WATER, basis='aug-cc-pvdz', verbose=0)
    h, s = hf.get_hcore(mol), mol.intor('int1e_ovlp')
    x = _orthogonalizer(s, np.linalg.eigvalsh(s)[2])   # drops three directions
    assert x.shape[1] < x.shape[0]
    monkeypatch.setattr(distributed_df, 'elpa_ranks', lambda *a: True)
    monkeypatch.setattr(distributed_df, 'elpa_eigh',
                        lambda a, comm, **kw: scipy.linalg.eigh(a))
    mf = scf.RHF(mol)
    assert _shared_eigh(mf, object()) == [('_eigh', None)]
    e0, c0 = hf.eig(h, s)
    e, c = mf._eigh(h, s)
    assert np.abs(e - e0).max() < 1e-10
    assert np.abs(np.abs(c) - np.abs(c0)).max() < 1e-8
    e, c = mf._eigh(h, s, False, x)
    ex, cx = scipy.linalg.eigh(x.T @ h @ x)
    assert c.shape == (x.shape[0], x.shape[1])
    assert np.abs(e - ex).max() < 1e-10
    assert np.abs(np.abs(c) - np.abs(x @ cx)).max() < 1e-8
    assert np.abs(c.T @ s @ c - np.eye(x.shape[1])).max() < 1e-10
    monkeypatch.setattr(distributed_df, 'elpa_eigh', lambda a, comm, **kw: None)
    e, c = mf._eigh(h, s)
    own = type(mf)._eigh(mf, h, s)
    assert np.array_equal(e, own[0]) and np.array_equal(c, own[1])


def _eigh_213(self, h, s, overwrite=False, x=None):
    """pyscf 2.13.1's `SCF._eigh` (hf.py), here so the workstation's pyscf
    2.12 can stand in for it."""
    if x is None:
        e, c = scipy.linalg.eigh(h, s, overwrite_a=overwrite)
    else:
        e, c = scipy.linalg.eigh(x.conj().T.dot(h).dot(x), overwrite_a=True)
        c = x.dot(c)
    idx = np.argmax(np.abs(c), axis=0)
    c[:, c[idx, np.arange(c.shape[1])] < 0] *= -1
    return e, c


def _eig_213(self, h, s, overwrite=False, x=None):
    """pyscf 2.13.1's `SCF.eig`: the loop's `mf.eig(fock, s1e, x=x_orth)`."""
    return self._eigh(h, s, overwrite, x)


def test_installed_solve_under_pyscf_213s_signature(monkeypatch):
    """With `SCF._eigh` / `SCF.eig` as pyscf 2.13.1 has them, the loop's
    `mf.eig(h, s, x=x)` goes through the installed solve (x^T h x through
    the stand-in ELPA) and, where ELPA declines, through 2.13's own `_eigh`
    with the same arguments, bit for bit."""
    monkeypatch.setattr(hf.SCF, '_eigh', _eigh_213)
    monkeypatch.setattr(hf.SCF, 'eig', _eig_213)
    mol = gto.M(atom=WATER, basis='aug-cc-pvdz', verbose=0)
    h, s = hf.get_hcore(mol), mol.intor('int1e_ovlp')
    x = _orthogonalizer(s, np.linalg.eigvalsh(s)[2])
    monkeypatch.setattr(distributed_df, 'elpa_ranks', lambda *a: True)
    monkeypatch.setattr(distributed_df, 'elpa_eigh',
                        lambda a, comm, **kw: scipy.linalg.eigh(a))
    mf = scf.RHF(mol)
    assert _shared_eigh(mf, object()) == [('_eigh', None)]
    e, c = mf.eig(h, s, x=x)
    e0, c0 = _eigh_213(mf, h, s, False, x)
    assert c.shape == c0.shape and np.abs(e - e0).max() < 1e-10
    assert np.abs(np.abs(c) - np.abs(c0)).max() < 1e-8
    e, c = mf.eig(h, s)
    e0, c0 = _eigh_213(mf, h, s)
    assert np.abs(e - e0).max() < 1e-10
    monkeypatch.setattr(distributed_df, 'elpa_eigh', lambda a, comm, **kw: None)
    for args in ((), (False, x), (True, x)):
        e, c = mf.eig(h.copy(), s.copy(), *args)
        e0, c0 = _eigh_213(mf, h.copy(), s.copy(), *args)
        assert np.array_equal(e, e0) and np.array_equal(c, c0)


def test_the_default_keeps_shared_solves_serial(monkeypatch):
    """The default `layout.shared_eigensolve_min` is None, off: with pyelpa
    importable and more than one genuine rank, `elpa_ranks` says serial at
    any size, before asking ELPA; a set field still reaches ELPA's question."""
    class Eight:                    # a communicator of 8 ranks, taken as genuine
        def Get_size(self):
            return 8

        def allreduce(self, value, op=None):
            return value
    asked = []
    monkeypatch.setitem(sys.modules, 'mpi4py.MPI', types.SimpleNamespace(MIN=None))
    monkeypatch.setattr(diagonalization, 'shares_eigensolves', lambda comm: True)
    monkeypatch.setattr(diagonalization, '_try_init_mpi',
                        lambda: asked.append(1) or True)
    assert Numerics().layout.shared_eigensolve_min is None
    for n in (1000, 4810, 10 ** 6):
        assert not elpa_ranks(n, Eight())
        assert not elpa_ranks(n, Eight(), Numerics())
    assert not asked
    assert elpa_ranks(1000, Eight(), Numerics(layout={'shared_eigensolve_min': 1000}))
    assert asked
