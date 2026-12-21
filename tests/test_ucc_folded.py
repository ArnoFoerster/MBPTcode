"""The folded UCC self-energy in pole form (src/SingleReference/CC/ucc/folded.py), Ne/6-31G with the 1s frozen, UCCSD at
two nested commutators: on the Dyson matrix (2h1p + 2p1h) it equals the dense partitioning off the real axis and its
roots with orbital weight are the matrix's; on the restricted non-Dyson cation matrix (1h + 2h1p) its roots with 1h
weight are the cation eigenvalues with 1h weight and the HOMO's diagonal root is the principal IP. A fold cut short is
kept and flagged; anything but an IPUCC or a DysonUCC is refused.
"""
import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerics.numerics import Numerics
from src.CodeGeneration.ucc.generate import GenerateUCC
from src.SingleReference.CC.ucc.cache import UCCSpec
from src.SingleReference.CC.ucc.dyson import DysonUCC
from src.SingleReference.CC.ucc.folded import FoldNotConverged, folded_self_energy
from src.SingleReference.CC.ucc.ucc import IPUCC
from tests.pole_form_root import diagonal_root


#: the pole form against the dense partitioning (Ha)
PARTITION_TOL = 1e-10
#: roots of the fold against dense eigenvalues, and a diagonal root without orbital mixing (Ha)
ROOT_TOL = 1e-9
#: a diagonal root of the Dyson fold, where the diagonal equation drops orbital mixing, against the principal root (Ha)
DIAGONAL_TOL = 1e-3


@pytest.fixture(scope='module')
def neon():
    GenerateUCC(UCCSpec(rank=2, bch=2, kmax=2, spin='restricted'),
                UCCSpec(rank=2, bch=2, kmax=2, spin='restricted', dyson=True), log=None)
    mf = scf.RHF(gto.M(atom='Ne', basis='6-31g', verbose=0))
    mf.conv_tol = 1e-12
    return mf.run()


@pytest.fixture(scope='module')
def dyson22(neon):
    dy = DysonUCC(neon, rank=2, bch=2, kmax=2, frozen_core=1)
    dy.solve_ground()
    return dy


def test_fold_of_the_dyson_matrix(dyson22):
    """f + Sigma(omega) in pole form: the dense partitioning off the real axis, and every root with orbital weight."""
    dy = dyson22
    fold, info = folded_self_energy(dy)
    assert info['converged'] and info['krylov_dim'] < dy.dim
    m = dy.dense_matrix()
    n = dy.n
    for z in (0.3 + 0.5j, 1.0j, -0.2 + 0.05j):
        ref = m[:n, :n] + m[:n, n:] @ np.linalg.solve(z * np.eye(dy.dim - n) - m[n:, n:], m[n:, :n])
        assert np.max(np.abs(fold(z) - ref)) < PARTITION_TOL
    roots, weights = fold.roots()
    w, v = np.linalg.eigh(0.5 * (m + m.T))
    big = np.sum(v[:n] ** 2, axis=0) > dy.numerics.ucc.fold_weight_min
    for e in w[big]:
        assert np.min(np.abs(roots - e)) < ROOT_TOL
    assert abs(np.sum(weights) - n) < PARTITION_TOL
    # every orbital here mixes with one of its symmetry in the other sector (2p with the virtual 3p, 2s and 3s with
    # each other), which the diagonal equation drops: 7e-4 Ha for the 2p HOMO
    for p in (dy.homo(), 0, dy.lumo()):
        root, z = diagonal_root(fold, p)
        assert abs(root - dy.principal_root(p)[0]) < DIAGONAL_TOL


def test_fold_of_the_cation_matrix(neon):
    """Restricted IP-UCC (non-Dyson): the roots of H_eff(Omega) with 1h weight are the cation eigenvalues with 1h
    weight, and the diagonal root of the HOMO is its principal IP."""
    ucc = IPUCC(neon, rank=2, bch=2, kmax=2, spin='restricted', frozen_core=1)
    ucc.solve_ground()
    fold, info = folded_self_energy(ucc)
    assert info['converged']
    m = ucc.dense_matrix()
    n1 = ucc.blocks[0].size
    w, v = np.linalg.eigh(0.5 * (m + m.T))
    roots, _ = fold.roots()
    for e in w[np.sum(v[:n1] ** 2, axis=0) > ucc.numerics.ucc.fold_weight_min]:
        assert np.min(np.abs(roots - e)) < ROOT_TOL
    root, _ = diagonal_root(fold, ucc.homo())
    assert abs(root - ucc.principal_ip(ucc.homo())[0]) < ROOT_TOL


def test_short_fold_is_kept_and_flagged(neon, dyson22):
    short = DysonUCC(neon, rank=2, bch=2, kmax=2, frozen_core=1, numerics=Numerics(ucc={'fold_max_steps': 1}))
    short.set_amplitudes(dyson22.t)
    with pytest.warns(FoldNotConverged):
        fold, info = folded_self_energy(short)
    assert info['converged'] is False and np.all(np.isfinite(fold.poles))
    assert info['numerical_flags'][0]['flag'] == 'ucc_fold_unconverged'
    assert short.numerical_flags[-1]['flag'] == 'ucc_fold_unconverged'


def test_other_solvers_and_unsolved_ones_are_refused(neon):
    with pytest.raises(TypeError, match='IPUCC or a DysonUCC'):
        folded_self_energy(object())
    with pytest.raises(RuntimeError, match='solve_ground'):
        folded_self_energy(DysonUCC(neon, rank=2, bch=2, kmax=2, frozen_core=1))
    with pytest.raises(RuntimeError, match='solve_ground'):
        folded_self_energy(IPUCC(neon, rank=2, bch=2, kmax=2, spin='restricted', frozen_core=1))
