"""The excited-state step's memory, estimated and checked before the first SCF.

`rank_memory.excited_step_estimate` adds up what a rank holds through the
excited-state step (its rows of the factors and of proj(tau), a frequency's
screening, the continuum's surface matrices and kept cavity tiles), and
`run_tadf` refuses a run with an excited stage whose estimate exceeds
max_memory before its first SCF (`stages.step_memory`), naming each part.

Gated:
  * the parts at a 272-atom emitter in aug-cc-pVDZ (nao 4520, naux 13508,
    17300 surface points) over 32 ranks against their sizes worked by hand,
    the cavity's including the reaction-field matrix's working set,
    the continuum and the cavity only where there is a surface, and the
    rows' parts shrinking with the rank count;
  * the refusal names every part, the total and the budget, and a budget
    above the total passes;
  * a dry run of formaldehyde in toluene with an excited stage refuses at
    1 MB a rank and passes at 4000; a ground-state run is not checked.

Run: pytest tests/test_rank_memory.py
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.Base.numerics.constants import ISDF_PIVOT_POINTS_PER_ATOM  # noqa: E402
from src.Base.numerics.numerics import Numerics  # noqa: E402
from src.photophysics.rank_memory import (excited_step_estimate,  # noqa: E402
                                          require_excited_step_fits)
from src.photophysics.stages import run_tadf  # noqa: E402
from src.photophysics.store import Store  # noqa: E402
from tests.photophysics_cases import (FORMALDEHYDE_B, declaration,  # noqa: E402
                                      scf_route)

NAO, NAUX, NATM, N_SURF, NTAU = 4520, 13508, 272, 17300, 20
NUM = Numerics().derive('a gate at emitter size', quadrature={'ntau_gw': NTAU})


def test_the_parts_at_emitter_size():
    est = excited_step_estimate(NAO, NAUX, NATM, 32, NUM, n_surf=N_SURF)
    rows = -(-ISDF_PIVOT_POINTS_PER_ATOM * NATM // 32)
    assert est['factors'] == pytest.approx(rows * (2 * NAO + 2 * NAUX) * 8e-9)
    assert est['proj_tau'] == pytest.approx(
        2 * NTAU * -(-NAUX // 32) * NAUX * 8e-9)
    assert est['screening'] == pytest.approx(4 * NAUX ** 2 * 8e-9)
    assert est['continuum'] == pytest.approx(5 * N_SURF ** 2 * 8e-9)
    # kept tiles, one tile's integrals, the window (3 terms past the block
    # budget at this nao), the running sum and the result of _get_vmat
    term = NAO ** 2 * 8e-9
    assert est['cavity'] == pytest.approx(2.0 + 0.5 + max(0.5, 3 * term)
                                          + 2 * term)
    gas = excited_step_estimate(NAO, NAUX, NATM, 32, NUM)
    assert set(gas) == {'factors', 'proj_tau', 'screening'}
    assert gas['factors'] < est['factors']
    more = excited_step_estimate(NAO, NAUX, NATM, 64, NUM, n_surf=N_SURF)
    assert more['factors'] < est['factors']
    assert more['proj_tau'] < est['proj_tau']
    assert more['continuum'] == est['continuum']


def test_the_refusal_names_every_part():
    est = excited_step_estimate(NAO, NAUX, NATM, 32, NUM, n_surf=N_SURF)
    total = sum(est.values())
    assert require_excited_step_fits(est, 100000, 32) == pytest.approx(total)
    with pytest.raises(MemoryError) as err:
        require_excited_step_fits(est, 1000 * total * 0.5, 32)
    text = str(err.value)
    for name in est:
        assert name in text
    assert f'{total:.3g} GB' in text and '32 rank(s)' in text


def test_a_run_with_an_excited_stage_is_checked_before_its_first_scf(
        tmp_path):
    d = declaration(*FORMALDEHYDE_B, *scf_route('df', 900))
    with pytest.raises(MemoryError, match='excited-state step'):
        run_tadf(d, Store(tmp_path, d), max_memory=1, stages=('s0', 'vert'),
                 dry_run=True)
    assert run_tadf(d, Store(tmp_path, d), max_memory=4000,
                    stages=('s0', 'vert'), dry_run=True) == {}
    assert run_tadf(d, Store(tmp_path, d), max_memory=1, stages=('s0',),
                    dry_run=True) == {}
