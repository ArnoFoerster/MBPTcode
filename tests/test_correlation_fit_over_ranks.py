"""The correlation fit over ranks is rank 0's on every rank.

`correlation_df` builds the RI fit the tiled MP2 and ADC(2) forces read
(`ee_ri_fold.bare_factors`, `ee_relaxed_density.core_factors`). Built on each
rank alone, its metric factor follows each rank's own spectrum: where an
eigenvalue of the auxiliary metric lies within round-off of the
eigen-replacement's cut, ranks take different factors and keep different
numbers of auxiliary rows, and every collective sized by those rows then
differs between the ranks, which waits for ever. Gated here, water
aug-cc-pVDZ / aug-cc-pVDZ-RI:

  * one process: the build is pyscf's on the factor the spectrum gives (the
    code path unchanged; bit for bit against the base in the series' probe)
  * two and three simulated ranks whose own spectra would disagree at the cut
    (planted): every rank holds rank 0's tensor, row count and bits
  * ranks with different free memory (planted): every rank takes rank 0's
    choice of memory or disk, and the two hold the same tensor
  * a rank whose rows differ from rank 0's after the build (planted, a defect)
    is refused on every rank, none left waiting

The same under real ranks: tests/test_correlation_fit_mpi.py.
"""

import numpy as np
import pytest
from pyscf import df, gto, lib
from pyscf.df import incore
from pyscf.df.incore import LINEAR_DEP_THR

from src.Base.factorization import distributed_df
from src.Base.factorization.distributed_df import (correlation_df,
                                                   metric_mode)
from src.Base.utils.parallel.mpi_grid import current_comm
from src.Base.utils.parallel.simulated_comm import run_simulated
from tests.molecules import WATER

BASIS, AUXBASIS = 'aug-cc-pvdz', 'aug-cc-pvdz-ri'
MAX_MEMORY = 4000


@pytest.fixture(scope='module')
def mol():
    return gto.M(atom=WATER, basis=BASIS, verbose=0)


def _tensor(with_df):
    """The whole fitted tensor, (naux, nao_pair), wherever it is held."""
    return np.concatenate(list(with_df.loop()), axis=0)


def _rank():
    comm = current_comm()
    return 0 if comm is None else comm.Get_rank()


def _built(comm, mol):
    return _tensor(correlation_df(mol, AUXBASIS, MAX_MEMORY, comm))


@pytest.mark.parametrize('size', [None, 1])
def test_one_process_takes_pyscfs_build(mol, size, monkeypatch):
    """No communicator, or one rank: pyscf's own build on the factor the
    spectrum gives (the arithmetic as before, bit for bit against the base
    in the series' probe), never the build on rank 0's factor."""
    def refused(*args, **kwargs):
        raise AssertionError('the rank-0 build ran on one process')
    monkeypatch.setattr(distributed_df, '_build_on_rank0_factor', refused)
    if size is None:
        t = _built(None, mol)
    else:
        t, = run_simulated(_built, 1, mol)
    auxmol = df.addons.make_auxmol(mol, AUXBASIS)
    mode = metric_mode(auxmol.intor('int2c2e', hermi=1))
    want = incore.cholesky_eri(mol, int3c='int3c2e_sph', int2c='int2c2e_sph',
                               auxmol=auxmol, max_memory=MAX_MEMORY,
                               decompose_j2c=mode, lindep=LINEAR_DEP_THR)
    assert t.shape == want.shape
    np.testing.assert_allclose(t, want, rtol=0, atol=1e-12)


@pytest.fixture
def split_spectra(monkeypatch):
    """Each rank but rank 0 reads its spectrum as the other side of the cut,
    and its eigen-replacement keeps one row fewer: the split a metric with an
    eigenvalue at the cut gives ranks that decide alone."""
    mode, decompose = distributed_df.metric_mode, distributed_df._eig_decompose

    def planted_mode(j2c):
        m = mode(j2c)
        return m if _rank() == 0 else ('cd' if m == 'eig' else 'eig')

    def planted_decompose(dev, j2c, lindep=LINEAR_DEP_THR):
        low = decompose(dev, j2c, lindep)
        return low if _rank() == 0 else low[1:]
    monkeypatch.setattr(distributed_df, 'metric_mode', planted_mode)
    monkeypatch.setattr(distributed_df, '_eig_decompose', planted_decompose)


@pytest.mark.parametrize('size', [2, 3])
def test_ranks_split_at_the_cut_hold_rank0s_tensor(mol, size, split_spectra):
    tensors = run_simulated(_built, size, mol)
    for t in tensors[1:]:
        assert t.shape == tensors[0].shape
        assert np.array_equal(t, tensors[0])


@pytest.mark.parametrize('rank0_fits', [True, False])
def test_ranks_with_different_free_memory_take_rank0s_storage(
        mol, rank0_fits, monkeypatch):
    """Rank 0 with room and the others without, and the other way round:
    every rank stores the tensor where rank 0 does, and memory and disk hold
    the same tensor."""
    current = lib.current_memory

    def planted(*args, **kwargs):
        full = (_rank() == 0) != rank0_fits
        return (2.0 * MAX_MEMORY, 0.0) if full else current(*args, **kwargs)
    monkeypatch.setattr(lib, 'current_memory', planted)

    def built(comm):
        with_df = correlation_df(mol, AUXBASIS, MAX_MEMORY, comm)
        return isinstance(with_df._cderi, np.ndarray), _tensor(with_df)
    out = run_simulated(built, 3)
    assert [in_memory for in_memory, _ in out] == [rank0_fits] * 3
    for _, t in out[1:]:
        assert np.array_equal(t, out[0][1])
    monkeypatch.setattr(lib, 'current_memory', current)
    other = run_simulated(built, 2)
    assert other[0][0] is True
    assert np.array_equal(other[0][1], out[0][1])


def test_rows_unlike_rank0s_are_refused_on_every_rank(mol, monkeypatch):
    """A rank that ends with another row count than rank 0 (a defect: the
    build hands every rank rank 0's factor) raises on every rank."""
    factor = distributed_df.rank0_metric_factor

    def planted(*args, **kwargs):
        low, mode = factor(*args, **kwargs)
        # one row fewer, taken as a product so the solve itself still runs
        return (low, mode) if _rank() == 0 else (low[1:], 'eig')
    monkeypatch.setattr(distributed_df, 'rank0_metric_factor', planted)

    def verdict(comm):
        try:
            correlation_df(mol, AUXBASIS, MAX_MEMORY, comm)
        except RuntimeError as exc:
            return str(exc)
        return None
    for text in run_simulated(verdict, 3):
        assert text is not None and 'auxiliary rows' in text
