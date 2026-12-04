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

Each case runs in a fresh Python process whose BLAS pool is created at
BLAS_WRAP_MIN_THREADS (the thread variables set before numpy loads), so the
test only ever lowers a pool from its load-time size, as the wraps do. Raised
above that size through threadpoolctl (a tier runner loads BLAS at two
threads), the pthreads OpenBLAS bundled with numpy 1.26 crashes on its next
threaded GEMM (pyscf's cholesky_eri, signal 11).

FAILS without the wraps: each of the four ran its kernel at the pool's count.
"""
import json
import os
import subprocess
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

#: the thread variables a BLAS or OpenMP runtime reads when it loads
THREAD_VARIABLES = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                    'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
                    'NUMEXPR_NUM_THREADS')
CHILD_TIMEOUT_S = 600


def _h2o():
    return gto.M(atom='O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587',
                 basis='sto-3g', verbose=0)


def _make_scf(mol):
    mf = scf.RHF(mol).density_fit(auxbasis='weigend')
    mf.conv_tol, mf.conv_tol_grad = 1e-11, 1e-9
    return mf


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


def _child(path, count, tmp_path):
    """In the fresh process: the pool lowered to `count` from its load-time
    BLAS_WRAP_MIN_THREADS, `path` run with every SCF kernel call recording
    the BLAS count it ran at; one JSON line out."""
    seen = []
    original = hf.SCF.kernel

    def recording(self, *a, **k):
        seen.append(blas_threads())
        return original(self, *a, **k)

    hf.SCF.kernel = recording
    threads._controller(refresh=True)
    loaded = blas_threads()
    if loaded != BLAS_WRAP_MIN_THREADS:
        return {'skip': f'the linked BLAS loaded at {loaded} threads, not '
                        f'{BLAS_WRAP_MIN_THREADS}'}
    limits = threadpoolctl.threadpool_limits(limits=count, user_api='blas')
    threads._controller(refresh=True)
    try:
        if blas_threads() != count:
            return {'skip': f'the linked BLAS cannot be set to {count} threads'}
        PATHS[path](_h2o(), tmp_path, seen)
        return {'kernel_counts': seen, 'after': blas_threads()}
    finally:
        limits.restore_original_limits()


def _in_fresh_process(path, count, tmp_path):
    """`_child` in a new interpreter whose BLAS and OpenMP pools are created
    at BLAS_WRAP_MIN_THREADS; its result, or a skip it asked for."""
    env = dict(os.environ, **{v: str(BLAS_WRAP_MIN_THREADS)
                              for v in THREAD_VARIABLES})
    run = subprocess.run([sys.executable, os.path.abspath(__file__), '--child',
                          path, str(count), str(tmp_path)],
                         env=env, capture_output=True, text=True,
                         timeout=CHILD_TIMEOUT_S)
    assert run.returncode == 0, (run.returncode, run.stderr[-3000:])
    out = json.loads(run.stdout.strip().splitlines()[-1])
    if 'skip' in out:
        pytest.skip(out['skip'])
    return out


@pytest.mark.parametrize('path', sorted(PATHS))
def test_the_single_rank_scf_runs_at_one_blas_thread(path, tmp_path):
    """At the threshold count the kernel sees one BLAS thread, and the pool
    is back at the count after."""
    out = _in_fresh_process(path, BLAS_WRAP_MIN_THREADS, tmp_path)
    assert out['kernel_counts'] and set(out['kernel_counts']) == {1}, out
    assert out['after'] == BLAS_WRAP_MIN_THREADS


@pytest.mark.parametrize('path', sorted(PATHS))
def test_below_the_threshold_the_kernel_keeps_the_pool(path, tmp_path):
    """Below BLAS_WRAP_MIN_THREADS nothing is limited."""
    count = BLAS_WRAP_MIN_THREADS - 1
    out = _in_fresh_process(path, count, tmp_path)
    assert out['kernel_counts'] and set(out['kernel_counts']) == {count}, out


if __name__ == '__main__':
    if sys.argv[1:2] == ['--child']:
        print(json.dumps(_child(sys.argv[2], int(sys.argv[3]), sys.argv[4])))
        sys.exit(0)
    sys.exit(pytest.main([__file__, '-q']))
