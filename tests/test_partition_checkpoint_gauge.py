"""A partition checkpoint restores whatever local orbitals the localization
chose inside each fragment, and misses where the basis really differs.

The localization fixes each fragment's subspace and leaves the orbitals inside
it to a rotation that follows the arithmetic's rounding: on the ethylene dimer
below, the local orbitals of a run at 2 threads and of one at 1 thread differ
by such a rotation (overlap rows up to 0.58 off a permutation) while the
fragment projectors agree to 2e-11, and at 8 threads two localizations of one
mean field differ the same way. The checkpoint fingerprinted those local
orbitals, so a file written at one thread count, BLAS or node never restored
at another. It now names the partition's working basis
(`FragmentCanonical.mo_vectors`: the Fock eigenbasis inside each fragment,
each orbital signed by its largest coefficient), which every such rotation
shares. Pinned, on the dimer of tests/test_fragment_diabatic.py (TDA, dense
operator):

  * the working basis of orbitals rotated inside each fragment is the
    original's to rounding;
  * a partition checkpointed on the localized orbitals restores on the
    rotated ones without a solve, equal to a fresh build on them;
  * a rotation BETWEEN fragments (0.05 rad, one occupied orbital of each)
    misses every stage and solves again;
  * a degenerate pair of zeroth-order energies inside a fragment leaves the
    basis inside the pair to the local orbitals: a file written for one
    rotation misses for another, while the same rotation with the energies
    apart restores.

FAILS on main 3af86a73: the rotated orbitals missed every stage.
"""
import dataclasses
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.fragments import partition as fragment_partition
from src.fragments.checkpoint import PartitionCheckpoint
from src.fragments.localization import FragmentOrbitals
from src.fragments.partition import FragmentCanonical, FragmentPartition
from src.gradients.gwbse.fragment_bse import BSEOperator
from tests.test_fragment_diabatic import (AUX, BASIS, BOTH_CT, DIMER,
                                          FRAGMENTS, OMEGA0, PINNED_SET, SITES,
                                          factory)
from tests.isdf_test_grid import g1
from src.Base.numerics.numerics import numerics_of
from src.gradients.gwbse.excited_state import ExcitedStateChain
from pyscf import gto

#: the restored partition against a fresh build on the rotated orbitals,
#: over the largest element (the dense solves agree to rounding)
SAME_PARTITION_BAR = 1e-9
#: the working basis of rotated orbitals against the original's
SAME_BASIS_BAR = 1e-10


@pytest.fixture(scope='module')
def problem():
    mol = gto.M(atom=DIMER, basis=BASIS, verbose=0)
    chain = ExcitedStateChain(mol, factory, bse_tda=True,
                              numerics=numerics_of({'auxbasis': AUX,
                                                    'counts': g1(mol),
                                                    'qp_window': PINNED_SET}))
    operator = BSEOperator.from_chain(chain, route='dense')[0]
    return operator, FragmentOrbitals.from_mf(chain.mf0, FRAGMENTS)


def inside(labels, rng):
    """A random orthogonal rotation inside each fragment of `labels`."""
    r = np.zeros((len(labels), len(labels)))
    for k in np.unique(labels):
        idx = np.flatnonzero(labels == k)
        q, _ = np.linalg.qr(rng.standard_normal((idx.size, idx.size)))
        r[np.ix_(idx, idx)] = q
    return r


def rotated_inside(orbitals, seed=5):
    rng = np.random.default_rng(seed)
    return dataclasses.replace(
        orbitals, u_occ=orbitals.u_occ @ inside(orbitals.occ_labels, rng),
        u_vir=orbitals.u_vir @ inside(orbitals.vir_labels, rng))


def rotated_between(orbitals, angle=0.05):
    """One occupied orbital of fragment 0 turned into one of fragment 1."""
    i = int(np.flatnonzero(orbitals.occ_labels == 0)[0])
    j = int(np.flatnonzero(orbitals.occ_labels == 1)[0])
    g = np.eye(orbitals.nocc)
    c, s = np.cos(angle), np.sin(angle)
    g[[i, i, j, j], [i, j, i, j]] = c, -s, s, c
    return dataclasses.replace(orbitals, u_occ=orbitals.u_occ @ g)


@pytest.fixture
def solves(monkeypatch):
    """Count the block and guard solves of `FragmentPartition.build`."""
    calls = dict(blocks=0, guard=0)
    for name, key in (('_lowest', 'blocks'), ('_guard_lowest', 'guard')):
        def wrap(*a, _f=getattr(fragment_partition, name), _k=key, **kw):
            calls[_k] += 1
            return _f(*a, **kw)
        monkeypatch.setattr(fragment_partition, name, wrap)
    return calls


def build(operator, orbitals, checkpoint=None):
    return FragmentPartition.build(operator, orbitals, SITES, BOTH_CT,
                                   omega0=OMEGA0, checkpoint=checkpoint)


def test_the_working_basis_does_not_see_a_rotation_inside_a_fragment(problem):
    operator, orbitals = problem
    a = FragmentCanonical(orbitals, operator.eps).mo_vectors()
    b = FragmentCanonical(rotated_inside(orbitals), operator.eps).mo_vectors()
    for x, y in zip(a, b):
        assert np.abs(x - y).max() < SAME_BASIS_BAR


def test_a_rotation_inside_the_fragments_restores(problem, solves, tmp_path):
    operator, orbitals = problem
    build(operator, orbitals, PartitionCheckpoint(tmp_path, tag='t'))
    solved = dict(solves)
    assert solved['blocks'] > 0 and solved['guard'] > 0
    turned = rotated_inside(orbitals)
    restored = build(operator, turned, PartitionCheckpoint(tmp_path, tag='t'))
    assert solves == solved, 'a restore ran a solve'
    fresh = build(operator, turned)
    for name in ('a_pp', 'sigma', 'dsigma'):
        a, b = getattr(restored, name), getattr(fresh, name)
        assert np.abs(a - b).max() <= SAME_PARTITION_BAR * np.abs(b).max(), name


def test_a_rotation_between_fragments_misses(problem, solves, tmp_path):
    operator, orbitals = problem
    build(operator, orbitals, PartitionCheckpoint(tmp_path, tag='t'))
    first = dict(solves)
    build(operator, rotated_between(orbitals),
          PartitionCheckpoint(tmp_path, tag='t'))
    assert {k: solves[k] - first[k] for k in solves} == first


class Operator:
    """K x for a fixed symmetric K: the members `PartitionCheckpoint.bind`
    reads."""
    tda, nocc, nvir, omega = True, 3, 4, None
    dim = 12

    def __init__(self):
        k = np.random.default_rng(1).standard_normal((self.dim, self.dim))
        self.k = k + k.T

    def apply(self, x):
        return self.k @ x


@dataclasses.dataclass
class Orbitals:
    """Local orbitals that are the mean field's own (u = 1), so a
    fragment's Fock block is diag(eps) of its orbitals."""
    u_occ: np.ndarray
    u_vir: np.ndarray
    occ_labels: np.ndarray = dataclasses.field(
        default_factory=lambda: np.array([0, 0, 1]))
    vir_labels: np.ndarray = dataclasses.field(
        default_factory=lambda: np.array([0, 0, 1, 1]))
    nocc: int = 3
    nvir: int = 4


@pytest.mark.parametrize('degenerate', [True, False])
def test_a_degenerate_pair_inside_a_fragment_misses(tmp_path, degenerate):
    """Fragment 0's two virtual energies equal (or apart): a file bound to
    the local orbitals, read back for them rotated inside the fragments."""
    eps = np.array([-0.5, -0.4, -0.3, 0.1, 0.2, 0.3, 0.45])
    if degenerate:
        eps[4] = eps[3]
    local = Orbitals(np.eye(3), np.eye(4))
    turned = rotated_inside(local, seed=7)
    settings = dict(tol=1e-10, margin=0.01, dense_max=3000)
    first = PartitionCheckpoint(tmp_path, tag='t')
    first.bind(Operator(), local, eps, SITES, BOTH_CT, settings,
               FragmentCanonical(local, eps))
    first.save('block_0', extra={}, w=np.zeros(2), v=np.zeros((3, 2)))
    second = PartitionCheckpoint(tmp_path, tag='t')
    second.bind(Operator(), turned, eps, SITES, BOTH_CT, settings,
                FragmentCanonical(turned, eps))
    assert (second.load('block_0') is None) == degenerate


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
