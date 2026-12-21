"""Where `separable_factors` spends its wall clock, phase by phase.

The factorization is one function call, reused everywhere GW or BSE needs the
factors, and a `comm=` splits only `fit_M_streaming`'s three-centre pass.
`timings=` is a dict filled at the boundaries of every phase the call
graph actually has -- `fit_points` (`molecular_points_covariant`),
`fit_collocation` (the AO/aux collocation, the test-set selection, the
auxiliary metric LU factorization and the screening threshold, all one-time),
`fit_gram` (the Gram matrix and its balancing, read once before the
three-centre pass and once after), `fit_integrals` (the aux_e2 pass, with
`fit_blocks`/`fit_blocks_total` beside it; this rank's share of it under a
comm), `fit_integrals_reduce` (what closes the pass, the one collective under
a comm), `fit_cholesky` and `fit_solve` (`scipy`'s `posv` fuses the
two into one LAPACK call, so `fit_solve` is always 0.0 -- see
`fit_M_streaming`), `fit_assembly` (the fit's own V/Z/X tail plus
`separable_factors`'s dressed-metric and projection tail, added into one key
since the call graph does not actually keep them apart) and `fit_total`, the
whole call on whichever rank asked.

Gated here: the timers read the clock and touch no bit of the factorization,
against the same call without `timings=` serially and under a comm; every
key is present on every rank; the phases stay inside the total; a serial fit walks every block, so `fit_blocks` is
`fit_blocks_total`; and under a comm `fit_blocks` sums over ranks to
`fit_blocks_total`, so the two cannot silently drift into counting different
things.

Water/cc-pVDZ and ethylene/cc-pVTZ at tight `block_memory_gb` budgets, so the
three-centre pass is actually many blocks rather than the single block a
generous budget gives a molecule this small.

Run as a script, this file hands itself to pytest and exits with its verdict.
"""
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto, scf

from tests.pins import assert_same
from src.Base.numerics.numerics import Numerics
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.SingleReference.GW.space_time import separable_factors
from tests.isdf_test_grid import g1, duchemin_blase
from tests.molecules import WATER

ETHYLENE = ('C 0.0 0.0 0.667; C 0.0 0.0 -0.667; H 0.0 0.923 1.238; '
            'H 0.0 -0.923 1.238; H 0.0 0.923 -1.238; H 0.0 -0.923 -1.238')

#: (geometry, basis, block_memory_gb). The tight budgets cut the AO index one
#: shell per block, so the three-centre pass has many blocks and
#: `fit_blocks`/`fit_blocks_total` count an actual loop rather than the single
#: block a generous budget gives a molecule this small.
CASES = {'water': (WATER, 'cc-pvdz', 2e-4),
         'ethylene': (ETHYLENE, 'cc-pvtz', 1e-3)}

#: Ranks to simulate beside the serial case.
RANKS = (2, 3)

#: The phase keys that must sum to no more than `fit_total`.
PHASE_KEYS = ('fit_points', 'fit_collocation', 'fit_integrals',
              'fit_integrals_reduce', 'fit_gram', 'fit_cholesky', 'fit_solve',
              'fit_assembly')
ALL_TIMING_KEYS = PHASE_KEYS + ('fit_total', 'fit_blocks', 'fit_blocks_total')

#: s. Timers are read with time.time() at phase boundaries only, so a part may
#: exceed the whole by the time reading the clock itself costs between them.
TIMER_SLACK = 1e-3

@pytest.fixture(scope='module', params=sorted(CASES))
def case(request):
    """(name, mol, auxbasis, mf, block_memory_gb) for one molecule."""
    atom, basis, block_memory_gb = CASES[request.param]
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    auxbasis = basis + '-ri'
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    return dict(name=request.param, mol=mol, auxbasis=auxbasis, mf=mf,
                block_memory_gb=block_memory_gb)


def _factors(case, comm=None, timings=None):
    return separable_factors(case['mf'], case['mol'], auxbasis=case['auxbasis'],
                             numerics=duchemin_blase(Numerics(layout={'fit_gb': case['block_memory_gb']})),
                             comm=comm, timings=timings, counts=g1(case['mol']))


def _assert_factors_equal(old, new, where):
    """Two calls: the same factors to a few ulp under the recording BLAS
    (`assert_same`), within the vector class bar under another."""
    for name, a, b in zip(('X_mo', 'D', 'X_ao', 'coords'), old, new):
        assert np.asarray(a).dtype == np.asarray(b).dtype, (name, where)
        assert_same(b, a, unit='1', quantity='vector',
                    label=f'{name} moved {where}')


def test_serial_timings_move_no_bits(case):
    """Passing `timings=` only reads the clock; the factors it returns must
    be the ones an uninstrumented call returns."""
    without = _factors(case)
    t = {}
    with_t = _factors(case, timings=t)
    _assert_factors_equal(without, with_t, 'when timings= was passed')
    for key in ALL_TIMING_KEYS:
        assert key in t, key


@pytest.mark.parametrize('size', RANKS)
def test_distributed_timings_move_no_bits(case, size):
    """Same gate under a comm: every rank agrees with itself with and without
    `timings=`. Each rank gets its OWN dict -- a `run_simulated` rank runs in
    its own thread, and a dict shared across threads would race."""
    without = run_simulated(lambda comm: _factors(case, comm=comm), size)

    def with_timings(comm):
        t = {}
        return _factors(case, comm=comm, timings=t), t

    with_t = run_simulated(with_timings, size)
    for r in range(size):
        new, t = with_t[r]
        _assert_factors_equal(without[r], new, f'on rank {r} when timings= was passed')
        for key in ALL_TIMING_KEYS:
            assert key in t, (r, key)
        json.dumps(t)              # a caller may record it as JSON


def test_phase_boundaries_bound_the_total(case):
    """Serially one call walks every block, so `fit_blocks` is the total, and
    the phases sum to no more than the call they were cut from."""
    t = {}
    _factors(case, timings=t)
    assert sum(t[k] for k in PHASE_KEYS) <= t['fit_total'] + TIMER_SLACK
    assert t['fit_blocks'] == t['fit_blocks_total']
    assert t['fit_blocks'] > 1, 'the tight budget did not split the pass'
    assert t['fit_solve'] == 0.0


@pytest.mark.parametrize('size', RANKS)
def test_blocks_sum_to_the_total_under_a_comm(case, size):
    """Every rank's own `fit_blocks` -- the blocks IT walked -- adds up to the
    `fit_blocks_total` every rank reports identically, and the phases stay
    inside each rank's own total."""
    def one_rank(comm):
        t = {}
        _factors(case, comm=comm, timings=t)
        return t

    per_rank = run_simulated(one_rank, size)
    total = per_rank[0]['fit_blocks_total']
    assert total > max(RANKS)          # a comm with nothing to split tests nothing
    for t in per_rank:
        assert t['fit_blocks_total'] == total
        assert sum(t[k] for k in PHASE_KEYS) <= t['fit_total'] + TIMER_SLACK
    assert sum(t['fit_blocks'] for t in per_rank) == total


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
