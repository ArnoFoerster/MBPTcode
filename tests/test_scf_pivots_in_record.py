"""A chain read back from its record reads the reference SCF's pivoted points
too (`FrozenFrames.to_record`, `from_record`).

The ISDF-K SCF fit pivots the AO products once, at the chain's reference, and
every other geometry's SCF places those points. A record that left them out
made a resumed walk pivot again at the reference: the same points on one BLAS
stack, but near-tied pivots can flip on another machine and move the energy.
The chain record now holds the reference frames and the pivoted points, and
`from_record` places them: no pivot call, and the resumed chain is the
uninterrupted one bit for bit. A record written before they were kept still
loads, derives them afresh and warns once.

Water/cc-pVDZ Hartree-Fock on an ISDF-K mean field with pivoted AO products,
the dRPA ground state.
"""
import copy
import warnings

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.factorization import isdf_jk
from src.Base.factorization.isdf_jk import FrozenFrames, record_has_points
from src.Base.geometry.geometry import molecule_at
from src.Base.numerics.numerics import Numerics
from src.Base.utils.record_io import read_record, write_record
from src.gradients.isdf_mean_field import isdf_jk_with_force
from src.gradients.rpa.ground_state import RPAGroundStateChain
from src.gradients.surface_identity import frames_record
from tests.molecules import WATER_ROUNDED
from tests.pins import assert_same

NUMERICS = Numerics(isdf={'level': 'G1', 'test_set': 'ao_products',
                          'pivot_points': 120},
                   scf={'grid_level': 'G1'})


def factory(mol):
    mf = isdf_jk_with_force(scf.RHF(mol), auxbasis='cc-pvdz-ri',
                            numerics=NUMERICS)
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-10
    mf.kernel()
    return mf


@pytest.fixture
def pivots(monkeypatch):
    """The number of pivoting calls, counted where the ISDF-K handle makes them."""
    calls = []
    real = isdf_jk.pivoted_points

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)
    monkeypatch.setattr(isdf_jk, 'pivoted_points', counted)
    return calls


@pytest.fixture(scope='module')
def written(tmp_path_factory):
    mol = gto.M(atom=WATER_ROUNDED, basis='cc-pvdz', verbose=0)
    chain = RPAGroundStateChain(mol, factory, numerics=NUMERICS)
    path = tmp_path_factory.mktemp('rec') / 'chain'
    write_record(path, chain.to_record())
    return mol, chain, path


def test_a_resume_reads_the_selection_and_is_the_uninterrupted_run(written,
                                                                    pivots):
    mol, chain, path = written
    record = read_record(path)
    assert record_has_points(record['scf_frames'])
    n_fresh = len(pivots)
    resumed = RPAGroundStateChain.from_record(record, mol, factory)
    assert len(pivots) == n_fresh, 'a resume pivoted again'
    # the counter can fail: a fresh chain does pivot
    RPAGroundStateChain(mol, factory, numerics=NUMERICS)
    assert len(pivots) > n_fresh
    a, b = chain.mf0.with_df.selection, resumed.mf0.with_df.selection
    assert all(np.array_equal(x, y) for x, y in zip(a[0], b[0]))
    assert np.array_equal(a[1], b[1])
    assert np.array_equal(chain.scf_frames.frames, resumed.scf_frames.frames)
    # two SCFs on the same points: a few ulp on the recording BLAS, the energy
    # class bar elsewhere (the selection and frames above are stored copies)
    assert_same(chain.mf0.e_tot, resumed.mf0.e_tot, label='reference e_tot')
    away = mol.atom_coords().copy()
    away[1, 1] += 1e-2
    m1 = molecule_at(mol, away)
    assert_same(chain.total_energy(m1), resumed.total_energy(m1),
                label='displaced total energy')


def test_the_identity_of_the_frames_is_what_it_was(written):
    _, chain, _ = written
    assert set(frames_record(chain.scf_frames)) == {'convention', 'reference'}


def test_an_old_record_still_loads_pivots_afresh_and_warns_once(written,
                                                                 pivots):
    mol, _, path = written
    record = copy.deepcopy(read_record(path))
    del record['scf_frames']
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always')
        resumed = RPAGroundStateChain.from_record(record, mol, factory)
    ours = [w for w in seen if 'frames and pivoted points' in str(w.message)]
    assert len(ours) == 1 and issubclass(ours[0].category, RuntimeWarning)
    assert len(pivots) > 0
    assert resumed.scf_frames is not None


def test_the_frames_record_of_an_older_form_is_refused_by_from_record():
    old = {'convention': 'reference-body-fixed', 'reference': [[0.0, 0.0, 0.0]]}
    assert not record_has_points(old)
    with pytest.raises(ValueError, match='derived afresh'):
        FrozenFrames.from_record(old)
