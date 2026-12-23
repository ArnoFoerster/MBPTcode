"""Satellite roots by symmetry and configuration (src/SingleReference/CC/ucc/satellites.py).

  * Helpers: degenerate occupied shells, the irrep of every packed element against a direct product over its
    indices, label irreps, Pi partners of a linear molecule.
  * Water/6-31G with the 1s frozen (C2v): every converged satellite root of the restricted IP-UCC (three commutators,
    1h + 2h1p) is one of the lowest doublet eigenvalues of its irrep block of the dense matrix, and every Dyson-UCC root
    (two commutators, 2h1p + 2p1h, harmonic Davidson below the gap middle) a doublet eigenvalue of its block; the
    labelled satellites are found; an irrep asked for more Dyson roots than it has below the shift gives those it has,
    flagged; the gap probe and the dense check of every Dyson irrep find no missed root; a
    resumed solve takes nothing again.
  * HF/6-31G with the 1s frozen (C_infv in C2v): the Pi partner irrep copied from its pair equals its own solve.

The variants used here are generated when missing (pure Python, two and three commutators on 1h + 2h1p).
"""
import numpy as np
import pytest
from pyscf import gto, scf

from src.CodeGeneration.ucc.generate import GenerateUCC
from src.SingleReference.CC.ucc.cache import UCCSpec
from src.SingleReference.CC.ucc.dyson import DysonUCC
from src.Base.numerics.constants import UCC_SATELLITE_DOUBLET_MAX_RATIO
from src.SingleReference.CC.ucc.satellites import (ABELIAN_SUBGROUP, SatelliteRootsFewer, SatelliteSearch, doublet_weights,
                                                   element_irreps, label_irreps, occupied_shells, pi_partners)
from src.SingleReference.CC.ucc.ucc import IPUCC, AntisymmetricBlock

#: a converged root (residual 1e-5) against the dense eigenvalue it converged to (Ha); the eigenvalue error is
#: quadratic in the residual
ROOT_TOL = 1e-8

WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'
# SupInf labels of water (the labels of the SupInf reference data)
WATER_LABELS = [
    dict(label='2 2B1 (3a1)-1(1b1)-1(4a1)1', cls=['nd:1', 'nd:2'], d=1, one_h=True, irreps=['@nd:1'], n=1),
    dict(label='2 2A1 (1b1)-2(4a1)1', cls=['nd:1', 'nd:1'], d=1, one_h=True, irreps=['A'], n=1),
    dict(label='3 2B1 (3a1)-1(1b1)-1(4a1)1', cls=['nd:1', 'nd:2'], d=1, one_h=True, irreps=['@nd:1'], n=2),
]


def symmetric_rhf(atom, basis):
    mol = gto.M(atom=atom, basis=basis, verbose=0, symmetry=True)
    sub = ABELIAN_SUBGROUP.get(mol.topgroup)
    if sub:
        mol = gto.M(atom=atom, basis=basis, verbose=0, symmetry=True, symmetry_subgroup=sub)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    return mf.run()


@pytest.fixture(scope='module')
def water():
    GenerateUCC(*[UCCSpec(rank=2, bch=m, kmax=2, spin='restricted', dyson=d) for m, d in
                  ((2, False), (2, True), (3, False))], log=None)
    mf = symmetric_rhf(WATER, '6-31g')
    return mf, SatelliteSearch(mf, WATER_LABELS, frozen_core=1)


def test_helpers():
    assert occupied_shells(np.array([-1.0, -0.5, -0.4, -0.4 + 1e-7, -0.3])) == \
        {'nd:1': [4], 'd2:1': [2, 3], 'nd:2': [1], 'nd:3': [0]}
    rng = np.random.default_rng(0)
    o, v = rng.integers(0, 4, 3), rng.integers(0, 4, 5)
    block = AntisymmetricBlock([5, 3, 3], [(0,), (1, 2)])
    want = [v[a] ^ o[i] ^ o[j] for a, i, j in block.index_tuples()]
    assert np.array_equal(element_irreps(block, 'voo', o, v), want)
    shells = {'nd:1': [2], 'd2:1': [0, 1]}
    assert label_irreps(['A', '@d2:1'], 'C2v', shells, np.array([2, 3, 0])) == {0, 2}
    assert label_irreps(None, 'C2v', shells, np.array([2, 3, 0])) is None
    partners = pi_partners('Coov', 'C2v', shells, np.array([2, 3, 0]))
    assert set(partners) == {2, 3} and list(partners[2][1]) == [1, 0, 2]
    assert pi_partners('C2v', 'C2v', shells, np.array([2, 3, 0])) == {}


def irrep_spectrum(dense, space, ir):
    """(doublet, quartet) eigenvalues of the irrep block of a dense matrix."""
    idx = np.flatnonzero(space.irreps == ir)
    a = dense[np.ix_(idx, idx)]
    w, v = np.linalg.eigh(0.5 * (a + a.T))
    doublet = []
    for k in range(len(w)):
        x = np.zeros(space.dim)
        x[idx] = v[:, k]
        _, B, A, _, _ = space.parts(x)
        doublet.append(doublet_weights(B, A)[1] < UCC_SATELLITE_DOUBLET_MAX_RATIO)
    doublet = np.array(doublet)
    return w[doublet], w[~doublet]


def assert_exact_roots(rec, dense, space, sign):
    """Every converged root is an eigenvalue of its irrep block, of its own spin."""
    for ir, roots in rec['irrep_roots'].items():
        assert all(r['converged'] for r in roots)
        doublets, quartets = irrep_spectrum(dense, space, int(ir))
        for r in roots:
            w = doublets if r['spin_ratio'] < UCC_SATELLITE_DOUBLET_MAX_RATIO else quartets
            assert np.min(np.abs(w - sign * r['E'])) < ROOT_TOL, (ir, r['E'])


def test_ip_ucc_roots_are_the_lowest_doublets(water):
    mf, search = water
    ucc = IPUCC(mf, rank=2, bch=3, kmax=2, spin='restricted', frozen_core=1)
    rec = search.solve(ucc)
    space, dense = search._space(ucc), ucc.dense_matrix()
    assert_exact_roots(rec, dense, space, 1.0)
    for ir, roots in rec['irrep_roots'].items():
        # the corrections are projected on doublets: the roots are the lowest doublets, no quartet among them
        doublets, _ = irrep_spectrum(dense, space, int(ir))
        np.testing.assert_allclose(sorted(r['E'] for r in roots), doublets[:len(roots)], atol=ROOT_TOL)
    assert all('ip_eV' in s for s in rec['satellites'])


def test_dyson_roots_are_eigenvalues_and_resume(water):
    mf, search = water
    dy = DysonUCC(mf, rank=2, bch=2, kmax=2, frozen_core=1)
    rec = search.solve(dy)
    space = search._space(dy)
    assert_exact_roots(rec, dy.dense_matrix(), space, -1.0)
    assert all(-r['E'] < space.shift for rs in rec['irrep_roots'].values() for r in rs)
    # every irrep is small: the dense check certifies the nearest roots, and the probe finds nothing either
    assert set(rec['irrep_checks']) == set(rec['irrep_roots'])
    for ir, check in rec['irrep_checks'].items():
        assert check['dense'] is not None and check['missed'] == [] and not check['probe']['missed']
        assert len(check['dense']['window']) == len(rec['irrep_roots'][ir])
    assert all('ip_eV' in s for s in rec['satellites'])

    def refuse(*_):
        raise AssertionError('a converged irrep was solved again')

    dy.matvec_doublet = refuse
    again = search.solve(dy, record=rec)
    assert again['satellites'] == rec['satellites']


def test_an_irrep_with_fewer_dyson_roots_than_asked_for(water):
    mf, search = water
    dy = DysonUCC(mf, rank=2, bch=2, kmax=2, frozen_core=1)
    dy.solve_ground()
    space, dense = search._space(dy), dy.dense_matrix()
    below = {}
    for ir in np.unique(space.irreps):
        doublets, _ = irrep_spectrum(dense, space, int(ir))
        below[int(ir)] = doublets[doublets < space.shift]
    ir = min(below, key=lambda k: len(below[k]))
    want = below[ir]
    # the irrep's reference roots, and starts on the elements highest above the shift
    x0 = search._reference_starts(space, ir, len(want), search._choose_sign(space)[0])
    idx = np.flatnonzero(space.irreps == ir)
    for j in idx[np.argsort(-space.diag[idx])[:2]]:
        x0.append(space.project(np.eye(1, space.dim, j)[0]))
    count = len(want) + 1
    assert len(x0) >= count
    with pytest.warns(SatelliteRootsFewer):
        roots = search.converge_irrep(space, ir, count, x0)
    assert all(r['converged'] for r in roots)
    np.testing.assert_allclose(sorted(-r['E'] for r in roots), want, atol=ROOT_TOL)
    check = search.checks.pop(ir)
    assert check['missed'] == [] and len(check['dense']['window']) == len(want)
    assert search.numerical_flags.pop()['flag'] == 'ucc_satellite_fewer_roots'


def test_every_dyson_root_below_the_shift_through_solve(water):
    """A buffer larger than any irrep asks for every root there is, from the reference's own start vectors."""
    from src.Base.numerics.numerics import Numerics
    mf, _ = water
    numerics = Numerics().derive('all roots of each irrep', ucc={'satellite_buffer': 500})
    search = SatelliteSearch(mf, WATER_LABELS, frozen_core=1, numerics=numerics)
    dy = DysonUCC(mf, rank=2, bch=2, kmax=2, frozen_core=1)
    rec = search.solve(dy)
    space = search._space(dy)
    assert_exact_roots(rec, dy.dense_matrix(), space, -1.0)
    assert all(-r['E'] < space.shift for rs in rec['irrep_roots'].values() for r in rs)
    assert all(check['missed'] == [] for check in rec['irrep_checks'].values())


def test_pi_partner_copy_equals_its_own_solve():
    mf = symmetric_rhf('H 0 0 0; F 0 0 0.9168', '6-31g')
    labels = [dict(label='Pi satellite', cls=['d2:1', 'nd:1'], d=2, one_h=True, irreps=None, n=1)]
    search = SatelliteSearch(mf, labels, frozen_core=1)
    assert set(search.partners) == {2, 3}
    ucc = IPUCC(mf, rank=2, bch=2, kmax=2, spin='restricted', frozen_core=1)
    pi = {ir: n for ir, n in search.nroots.items() if ir in (2, 3)}
    assert len(pi) == 2, search.nroots
    copied = search.solve(ucc)['irrep_roots']
    search.partners = {}
    solved = search.solve(ucc, record={})['irrep_roots']
    for ir in pi:
        np.testing.assert_allclose(sorted(r['E'] for r in copied[str(ir)]),
                                   sorted(r['E'] for r in solved[str(ir)]), atol=ROOT_TOL)
    assert any('copied_from' in r for ir in pi for r in copied[str(ir)])


def test_the_satellite_davidson_space_reads_the_ucc_section(water, monkeypatch):
    """The satellite Davidson of each irrep holds max(ucc.satellite_max_subspace, ucc.satellite_space_per_root x roots)
    vectors; the default solve is the same as the search's own."""
    from src.Base.numerics.numerics import Numerics
    from src.SingleReference.CC.ucc import satellites
    mf, search = water
    seen = []
    real = satellites.solve_symmetric

    def spy(*args, **kwargs):
        seen.append((kwargs['nroots'], kwargs['max_subspace']))
        return real(*args, **kwargs)

    monkeypatch.setattr(satellites, 'solve_symmetric', spy)
    wide = Numerics().derive('a wider satellite space', ucc={'satellite_space_per_root': 500})
    ucc = IPUCC(mf, rank=2, bch=3, kmax=2, spin='restricted', frozen_core=1)
    SatelliteSearch(mf, WATER_LABELS, frozen_core=1, numerics=wide).solve(ucc)
    assert seen and all(space == max(wide.ucc.satellite_max_subspace, 500 * n) for n, space in seen)
