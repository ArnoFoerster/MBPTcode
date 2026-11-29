"""Dyson-form UCC (src/SingleReference/CC/ucc/dyson.py) against the determinant-space oracle (tests/ucc_oracle.py,
DysonOracle) and full CI.

  * The oracle's Dyson matrix with every satellite class and the exact transform has the full-CI spectrum of the
    (N+1) and (N-1) sectors on two-electron systems (H2/cc-pVDZ, LiH/6-31G with the 1s frozen), where projective UCCSD
    is exact: the construction (superoperator elements, orthogonalization, signs) is right.
  * Ne/6-31G with the 1s frozen, UCCSD at two and three nested commutators with 2h1p + 2p1h and with + 3h2p + 3p2h,
    and at four with 2h1p + 2p1h (merged restricted terms): with the oracle's amplitudes, every generated block
    (F, S, U) equals the oracle's element by element, the satellite block (C+, C-) on random vectors, and the
    doublet Davidson roots are the oracle's dense ones.
  * The Dyson matrix is symmetric; doublet relations (class 3 included) hold for the orbital-satellite rows and the
    matrix images of doublets; the doublet Davidson equals the dense roots and the dense branch.
  * Shortfalls are kept and flagged; inputs outside the method are refused.

Every module is generated here (pure Python; three commutators with 3h2p + 3p2h take the longest).
"""
import os
import sys

import numpy as np
import pytest
from pyscf import fci, gto, scf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ucc_oracle import DysonOracle, UCCOracle, sector_spectrum  # noqa: E402
from src.Base.numerics.numerics import Numerics               # noqa: E402
from src.CodeGeneration.ucc.generate import GenerateUCC       # noqa: E402
from src.SingleReference.CC.ucc.cache import UCCSpec          # noqa: E402
from src.SingleReference.CC.ucc.dyson import (DysonMetricSingular, DysonRootNotConverged,  # noqa: E402
                                              DysonUCC)

#: the exact transform over every class against full CI, every eigenvalue (Ha)
FCI_TOL = 1e-9
#: generated vs oracle elements and roots on the same amplitudes (Ha)
ELEMENT_TOL = 1e-12
#: symmetry of the Dyson matrix and the doublet relations (Ha)
HERMITIAN_TOL = 1e-12
#: Davidson (residual 1e-7) against dense roots (Ha)
ROOT_TOL = 1e-10
#: eigenvalues closer than this are one degenerate set, whose summed weight is compared (Ha)
DEGENERATE_HA = 1e-8
#: pole strengths of a Davidson root (residual 1e-7) against a dense eigenvector
Z_TOL = 1e-6

VARIANTS = ((2, 2), (2, 3), (3, 2), (3, 3), (4, 2))


def rhf(atom, basis):
    mf = scf.RHF(gto.M(atom=atom, basis=basis, verbose=0))
    mf.conv_tol = 1e-12
    return mf.run()


@pytest.fixture(scope='module')
def neon():
    GenerateUCC(*[UCCSpec(rank=2, bch=m, kmax=k, spin='restricted', dyson=d) for m, k in VARIANTS
                  for d in (False, True)], log=None)
    mf = rhf('Ne', '6-31g')
    return mf, UCCOracle(mf, frozen_core=1)


@pytest.fixture(scope='module')
def dyson22(neon):
    dy = DysonUCC(neon[0], rank=2, bch=2, kmax=2, frozen_core=1)
    dy.solve_ground()
    return dy


def oracle_amplitudes(oracle, amp_blocks):
    """The oracle's t1(a, i) and t2(a, i, b, j) as restricted blocks (closed shell)."""
    ab = oracle.t2.transpose(0, 2, 1, 3)
    aa = ab - ab.transpose(1, 0, 2, 3)
    blocks = {(1, 'aa'): oracle.t1, (1, 'bb'): oracle.t1, (2, 'abab'): ab, (2, 'aaaa'): aa, (2, 'bbbb'): aa}
    return [blocks[(n, p)].copy() for n, p, _ in amp_blocks]


def satellite_map(dy, oracle_dyson):
    """(position in the oracle's satellites, sign) of every packed satellite of dy: the determinant
    a1+..aK+ i_{K-1}..i_1 |0> (anion) or a1+..a_{K-1}+ i_K..i_1 |0> (cation) of each unique index tuple."""
    no = dy.ham.no
    na = oracle_dyson.sat['ea'].size
    pos, sign = [], []
    for sector, k, pat, block in dy.blocks:
        labels = block.index_tuples()
        nvir = k if sector == 'ea' else k - 1
        for lab in labels:
            vir = [(no + int(x), s) for x, s in zip(lab[:nvir], pat[:nvir])]
            occ = [(int(x), s) for x, s in zip(lab[nvir:], pat[nvir:])]
            j, s = oracle_dyson.satellite(sector, [(p, s, False) for p, s in occ]
                                          + [(p, s, True) for p, s in reversed(vir)])
            pos.append(j + (na if sector == 'ip' else 0))
            sign.append(s)
    return np.array(pos), np.array(sign)


def weighted_root(matrix, p):
    """(eigenvalue, weight on row p summed over its degenerate set) of the eigenvector of largest weight on p."""
    w, v = np.linalg.eigh(0.5 * (matrix + matrix.T))
    b = int(np.argmax(v[p] ** 2))
    return float(w[b]), float(np.sum(v[p, np.abs(w - w[b]) < DEGENERATE_HA] ** 2))


@pytest.mark.parametrize('atom,basis,frozen', [('H 0 0 0; H 0 0 0.74', 'cc-pvdz', 0),
                                               ('Li 0 0 0; H 0 0 1.6', '6-31g', 1)])
def test_exact_transform_over_every_class_is_full_ci(atom, basis, frozen):
    """Two electrons: projective UCCSD with the exact transform is the FCI ground state, and the Dyson matrix over
    every satellite has the FCI spectra of both sectors, E(N+1) - E_0 and -(E(N-1) - E_0)."""
    oracle = UCCOracle(rhf(atom, basis), frozen_core=frozen)
    e0 = oracle.solve_ground(None)
    solver = fci.direct_spin1.FCI()
    solver.conv_tol = 1e-13
    no = oracle.nocc
    e_fci = solver.kernel(oracle.h1, oracle.eri, oracle.norb, (no, no))[0]
    assert abs(e0 - e_fci) < FCI_TOL
    w = np.linalg.eigvalsh(DysonOracle(oracle).matrix)
    ref = np.concatenate([sector_spectrum(oracle, (no + 1, no)) - e_fci, e_fci - sector_spectrum(oracle, (no - 1, no))])
    assert w.size == ref.size
    assert np.max(np.abs(np.sort(w) - np.sort(ref))) < FCI_TOL


@pytest.mark.parametrize('bch,kmax', VARIANTS)
def test_generated_blocks_equal_the_oracle(neon, bch, kmax):
    mf, oracle = neon
    oracle.solve_ground(bch)
    od = DysonOracle(oracle, kmax=kmax)
    dy = DysonUCC(mf, rank=2, bch=bch, kmax=kmax, frozen_core=1)
    dy.set_amplitudes(oracle_amplitudes(oracle, dy.ipucc.amp_blocks))
    assert abs(dy.e0 - oracle.e0) < ELEMENT_TOL
    pos, sign = satellite_map(dy, od)
    assert sorted(pos) == list(range(od.S.shape[1]))
    assert np.max(np.abs(dy.F - od.F)) < ELEMENT_TOL
    assert np.max(np.abs(dy.S - od.S[:, pos] * sign)) < ELEMENT_TOL
    assert np.max(np.abs(dy.U - od.U[:, pos] * sign)) < ELEMENT_TOL
    class3 = np.array([k == 3 for _, k, _, b in dy.blocks for _ in range(b.size)])
    if kmax == 3:
        # two commutators cannot connect a bare orbital vector with a three-particle satellite; three can
        assert np.any(dy.U[:, class3]) and np.any(dy.S[:, class3]) == (bch >= 3)
        # the class-3 doublet relations (quartet removed) hold for the rows and the images of doublets
        for rows in (dy.S, dy.U):
            assert np.max(np.abs(np.array([dy.doublet(r) for r in rows]) - rows)) < HERMITIAN_TOL
        y = np.random.default_rng(0).standard_normal(dy.dim)
        y[dy.n:] = dy.doublet(y[dy.n:])
        assert np.max(np.abs(dy.matvec(y) - dy.matvec_doublet(y))) < HERMITIAN_TOL * np.linalg.norm(y) * 10
    na = od.sat['ea'].size
    ref = np.zeros((dy.nsat, dy.nsat))
    ref[:na, :na] = od.C['ea']
    ref[na:, na:] = od.C['ip']
    ref = ref[np.ix_(pos, pos)] * np.outer(sign, sign)
    # the satellite block on random vectors (a dense build costs one product per satellite)
    z = np.random.default_rng(1).standard_normal((4, dy.nsat))
    assert np.max(np.abs(np.array([dy.C(x) for x in z]) - z @ ref.T)) < ELEMENT_TOL * np.max(np.abs(ref)) * 10
    # principal roots: the doublet Davidson against the oracle's dense matrix
    for p in (dy.homo(), 0, dy.lumo()):
        e_ref, z_ref = weighted_root(od.matrix, p)
        e, _, z = dy.principal_root(p)
        assert abs(e - e_ref) < ROOT_TOL and dy.roots[p]['converged']
        if p != dy.homo():                                  # the 2p set is degenerate: z is one member's
            assert abs(z - z_ref) < Z_TOL


def test_dyson_matrix_is_symmetric_and_spin_adapted(dyson22):
    dy = dyson22
    assert dy.hermiticity() < HERMITIAN_TOL
    # the orbital-satellite rows are doublets, and the doublet matvec equals the full one on doublets
    for rows in (dy.S, dy.U):
        assert np.max(np.abs(np.array([dy.doublet(r) for r in rows]) - rows)) < HERMITIAN_TOL
    y = np.random.default_rng(0).standard_normal(dy.dim)
    y[dy.n:] = dy.doublet(y[dy.n:])
    assert np.max(np.abs(dy.matvec(y) - dy.matvec_doublet(y))) < HERMITIAN_TOL * np.linalg.norm(y) * 10


def test_davidson_roots_equal_dense(neon, dyson22):
    """Ne 2p, 2s IPs and the 3s EA, doublet Davidson against the dense Dyson matrix (2h1p + 2p1h)."""
    dy = dyson22
    full = dy.dense_matrix()
    assert np.max(np.abs(full - full.T)) < HERMITIAN_TOL
    for p in (dy.homo(), 0, dy.lumo()):
        e_ref, z_ref = weighted_root(full, p)
        value, z = dy.ip(p) if p < dy.ham.no else dy.ea(p)
        assert abs(-value - e_ref) < ROOT_TOL
        assert dy.roots[p]['converged']
        if p != dy.homo():
            assert abs(z - z_ref) < Z_TOL
    # the dense branch (matrix at most ucc.dense_limit rows) gives the same roots
    dense = DysonUCC(neon[0], rank=2, bch=2, kmax=2, frozen_core=1, numerics=Numerics(ucc={'dense_limit': dy.dim}))
    dense.set_amplitudes(dy.t)
    for p in (dy.homo(), 0, dy.lumo()):
        assert abs(dense.principal_root(p)[0] - dy.roots[p]['eigenvalue']) < ROOT_TOL


def test_shortfalls_are_kept_and_flagged(neon):
    num = Numerics(ucc={'root_max_cycle': 1, 'lowdin_floor': 0.9999})
    dy = DysonUCC(neon[0], rank=2, bch=2, kmax=2, frozen_core=1, numerics=num)
    with pytest.warns(DysonMetricSingular):
        dy.solve_ground()
    with pytest.warns(DysonRootNotConverged):
        ip, _ = dy.ip(dy.homo())
    assert np.isfinite(ip) and dy.roots[dy.homo()]['converged'] is False
    assert [f['flag'] for f in dy.numerical_flags] == ['dyson_ucc_metric_singular', 'dyson_ucc_root_unconverged']


def test_inputs_outside_the_method_are_refused(neon, dyson22):
    with pytest.raises(ValueError, match='restricted'):
        UCCSpec(rank=2, bch=2, kmax=2, dyson=True)
    with pytest.raises(ValueError, match='kmax'):
        UCCSpec(rank=2, bch=2, kmax=1, spin='restricted', dyson=True)
    with pytest.raises(ValueError, match='occupied'):
        dyson22.ip(dyson22.lumo())
    with pytest.raises(ValueError, match='virtual'):
        dyson22.ea(dyson22.homo())
    with pytest.raises(RuntimeError, match='solve_ground'):
        DysonUCC(neon[0], rank=2, bch=2, kmax=2, frozen_core=1).principal_root(0)
    with pytest.raises(ValueError, match='fraction'):
        Numerics(ucc={'lowdin_floor': 1.0})
    with pytest.raises(ValueError, match='rank'):
        DysonUCC(neon[0], rank=3, bch=2, kmax=2, frozen_core=1)
    with pytest.raises(ValueError, match='matrix-free'):
        DysonUCC(neon[0], rank=2, bch=2, kmax=2, frozen_core=1, numerics=Numerics(ucc={'dyson_row_limit': 1}))
