"""The single-rank SCFs hold BLAS at one thread under pyscf's OpenMP, as the
multi-rank SCF does.

pyscf's OpenMP pool runs the Fock build (the DF J/K contraction, the numint
grid pass); a BLAS pool as wide as it spins against it. The multi-rank SCF
(`distributed_df._converged_mean_field` over ranks) and the chain's own SCF
have long held BLAS at one thread there (`blas_single_threaded`). Four
single-rank SCFs did not:

  distributed_df._converged_mean_field   a world of one
  state_models.HFState.__call__          the scheme-B loop's 'loop_scf'
  eeADC.vertical.build_reference         the ADC(2) mean field
  isdf_jk.held_in_span                   the span-held re-solve

On a 16-core node (pthreads OpenBLAS 0.3.33, OpenMP waiting passively) the
45 loop SCFs of acrolein/cc-pVDZ in water, scheme B, one rank, took 58.7 s
with BLAS at sixteen threads and 37.3 s with it held at one, the energies
within 1e-12 Ha.

What is pinned: with the BLAS pool at BLAS_WRAP_MIN_THREADS, pyscf's SCF
kernel runs at one BLAS thread inside each of the four, and the pool is back
at its count after; below the threshold the wrap is a no-op and the kernel
runs at the ambient count, which keeps a workstation's records bitwise
(tests/test_blas_single_threaded.py). The library is not asked: every BLAS
the wrap can limit is limited, as on the ranks.

FAILS without the wraps: each of the four ran its kernel at the pool's count.
"""
import os
import sys
import types

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto, scf
from pyscf.scf import hf

from src.Base.numerics.constants import BLAS_WRAP_MIN_THREADS
from src.Base.utils.parallel import threads
from src.Base.utils.parallel.threads import blas_threads

threadpoolctl = pytest.importorskip('threadpoolctl')


@pytest.fixture
def h2o():
    return gto.M(atom='O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587',
                 basis='sto-3g', verbose=0)


def _make_scf(mol):
    mf = scf.RHF(mol).density_fit(auxbasis='weigend')
    mf.conv_tol, mf.conv_tol_grad = 1e-11, 1e-9
    return mf


@pytest.fixture
def kernel_counts(monkeypatch):
    """Every pyscf SCF kernel call records the BLAS count it ran at."""
    seen = []
    original = hf.SCF.kernel

    def recording(self, *a, **k):
        seen.append(blas_threads())
        return original(self, *a, **k)

    monkeypatch.setattr(hf.SCF, 'kernel', recording)
    return seen


def _pool_at(count):
    """The BLAS pool at `count` for the block, or a skip where the linked
    library cannot be set to it."""
    limits = threadpoolctl.threadpool_limits(limits=count, user_api='blas')
    threads._controller(refresh=True)
    if blas_threads() != count:
        limits.restore_original_limits()
        pytest.skip(f'the linked BLAS cannot be set to {count} threads')
    return limits


def _converged(mol):
    from src.Base.factorization.distributed_df import _converged_mean_field
    _converged_mean_field(_make_scf(mol), None, None, None)


def _loop_scf(mol):
    from src.gradients.state_models import HFState
    state = HFState(mol, _make_scf)
    state(np.zeros((mol.nao_nr(), mol.nao_nr())), 0.0)


def _adc_reference(mol, tmp_path):
    from src.SingleReference.ADC.eeADC.vertical import build_reference
    args = types.SimpleNamespace(jk_auxbasis='weigend', scf_conv_tol=1e-9,
                                 scf_conv_tol_grad=1e-5, max_memory=2000)
    build_reference(mol, args, None, str(tmp_path), False, None)


def _held_in_span(mol, seen):
    from src.Base.factorization.isdf_jk import held_in_span
    mf = _make_scf(mol)
    mf.kernel()                        # converged by its own factory first
    seen.clear()
    S = mol.intor('int1e_ovlp')
    w, v = np.linalg.eigh(S)
    held_in_span(mf, v / np.sqrt(w), {})   # the whole span, orthonormal in S


PATHS = {'distributed_df world of one': lambda mol, tmp, seen: _converged(mol),
         'loop_scf': lambda mol, tmp, seen: _loop_scf(mol),
         'ADC(2) reference': lambda mol, tmp, seen: _adc_reference(mol, tmp),
         'held_in_span': lambda mol, tmp, seen: _held_in_span(mol, seen)}


@pytest.mark.parametrize('path', sorted(PATHS))
def test_the_single_rank_scf_runs_at_one_blas_thread(path, h2o, kernel_counts,
                                                     tmp_path):
    """At the threshold count the kernel sees one BLAS thread, and the pool
    is back at the count after."""
    limits = _pool_at(BLAS_WRAP_MIN_THREADS)
    try:
        PATHS[path](h2o, tmp_path, kernel_counts)
        after = blas_threads()
    finally:
        limits.restore_original_limits()
    assert kernel_counts and set(kernel_counts) == {1}, kernel_counts
    assert after == BLAS_WRAP_MIN_THREADS


@pytest.mark.parametrize('path', sorted(PATHS))
def test_below_the_threshold_the_kernel_keeps_the_pool(path, h2o, kernel_counts,
                                                       tmp_path):
    """Below BLAS_WRAP_MIN_THREADS nothing is limited."""
    count = BLAS_WRAP_MIN_THREADS - 1
    limits = _pool_at(count)
    try:
        PATHS[path](h2o, tmp_path, kernel_counts)
    finally:
        limits.restore_original_limits()
    assert kernel_counts and set(kernel_counts) == {count}, kernel_counts


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
