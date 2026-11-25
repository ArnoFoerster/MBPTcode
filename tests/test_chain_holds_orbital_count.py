"""A chain keeps its reference's count of orbitals at every geometry.

An SCF may cut the near-null directions of the AO overlap at its own geometry
(pyscf from 2.13 below 1e-6, or a factory's own cut): where an overlap
eigenvalue crosses the threshold between two geometries the orbital count
would change inside one chain. The one place a chain takes a geometry's mean
field (`ReferenceMeanField.mean_field`) brings it to the reference's count,
whether the chain's factory built it (a gas or library walk) or it was
handed in (a scheme-B state model's, converged in its own field). Where the
counts agree the mean field is the one it was given, untouched.

Water/aug-cc-pVDZ Hartree-Fock: the factory cuts at a threshold between the
smallest overlap eigenvalue at the reference and at a geometry with the O-H
bonds shortened, so the reference keeps every direction and that geometry
would keep one fewer.
"""
import contextlib
import warnings

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.environment_seam import NoEnvironment
from src.Base.numerical_flags import collecting
from src.Base.factorization.isdf_jk import canonical_span_size, span_confined
from src.Base.numerics.numerics import Numerics
from src.gradients.reference_mean_field import ReferenceMeanField

R0 = 'O 0 0 0.117; H 0 0.757 -0.469; H 0 -0.757 -0.469'
SHORT = 'O 0 0 0.117; H 0 0.62 -0.36; H 0 -0.62 -0.36'


def smallest(mol):
    return float(np.linalg.eigvalsh(mol.intor_symmetric('int1e_ovlp'))[0])


@pytest.fixture(scope='module')
def molecules():
    return (gto.M(atom=R0, basis='aug-cc-pvdz', verbose=0),
            gto.M(atom=SHORT, basis='aug-cc-pvdz', verbose=0))


@pytest.fixture(scope='module')
def cut(molecules):
    w0, w1 = smallest(molecules[0]), smallest(molecules[1])
    assert w1 < w0
    return float(np.sqrt(w0 * w1))


def factory_cutting_at(cut):
    """A factory whose SCF cuts the basis at `cut` at its own geometry."""
    def build(mol):
        mf = scf.RHF(mol)
        mf.conv_tol, mf.conv_tol_grad = 1e-11, 1e-8
        kept = canonical_span_size(mol, cut)
        return mf if kept is None else span_confined(mf, kept, cut=cut,
                                                     by='factory')
    return build


class Holder(ReferenceMeanField):
    """What a chain sets for `ReferenceMeanField`."""

    def __init__(self, mol, scf_factory):
        self.mol0, self.scf_factory = mol, scf_factory
        self.environment = NoEnvironment()
        self.settings = Numerics()
        self.nocc = mol.nelectron // 2
        self.construction_seconds = {}
        self._init_reference(mol, scf_factory, None)

    def phase(self, key):
        return contextlib.nullcontext()


def n_orbitals(mf):
    return int(np.shape(mf.mo_coeff)[-1])


def test_the_factory_alone_changes_the_count(molecules, cut):
    mol0, mol1 = molecules
    build = factory_cutting_at(cut)
    a, b = build(mol0), build(mol1)
    a.kernel()
    b.kernel()
    assert n_orbitals(b) == n_orbitals(a) - 1


def test_a_walk_keeps_its_reference_count(molecules, cut):
    """The chain's own factory (a gas or library walk)."""
    mol0, mol1 = molecules
    chain = Holder(mol0, factory_cutting_at(cut))
    n0 = n_orbitals(chain.mf0)
    assert n0 == mol0.nao_nr()
    flags = []
    with collecting(flags), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        _, mf = chain.mean_field(mol1)
    assert n_orbitals(mf) == n0 and mf.converged
    assert [f['flag'] for f in flags] == ['orbital_count_changed']
    assert 'handed in' not in flags[0]['message']
    assert mf.span['frozen'] and mf.span['n_kept'] == n0
    # the same SCF in the full basis
    full = scf.RHF(mol1)
    full.conv_tol = 1e-11
    full.kernel()
    assert abs(mf.e_tot - full.e_tot) < 1e-8


def test_a_mean_field_handed_in_keeps_the_reference_count(molecules, cut):
    """A state model's mean field (a scheme-B walk) handed to the chain."""
    mol0, mol1 = molecules
    chain = Holder(mol0, factory_cutting_at(cut))
    given = factory_cutting_at(cut)(mol1)
    given.kernel()
    assert n_orbitals(given) == n_orbitals(chain.mf0) - 1
    flags = []
    with collecting(flags), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        _, mf = chain.mean_field(mol1, given)
    assert n_orbitals(mf) == n_orbitals(chain.mf0) and mf.converged
    assert [f['flag'] for f in flags] == ['orbital_count_changed']
    assert 'handed in' in flags[0]['message']


def test_an_equal_count_is_untouched(molecules, cut):
    mol0, mol1 = molecules
    chain = Holder(mol0, factory_cutting_at(cut / 1e3))
    given = scf.RHF(mol1)
    given.conv_tol = 1e-11
    given.kernel()
    before = np.array(given.mo_coeff, copy=True)
    flags = []
    with collecting(flags):
        _, mf = chain.mean_field(mol1, given)
    assert mf is given and np.array_equal(mf.mo_coeff, before)
    assert flags == []
    assert chain.held_count(given) is given
