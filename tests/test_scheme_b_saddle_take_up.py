"""A scheme-B S1 walk stored without the saddle check is checked, when taken up
with it, on the surface the walk ended on (formaldehyde cc-pVDZ in toluene,
scheme-b-eq, TDA, the DF SCF, the AO-product fit on 900 points, the walk's
refreeze pass on).

'<stage>_walked' keeps the record of the surface the walk ended on
(`SolvatedSurface.to_record`: its frozen chain, the orbitals that chain was
built on, its SCF fit frames, the loop's carried charges), and a launch with
the check takes the stored walk up through `Run.walked`, which restores that
surface (`Run.scheme_b_restored`) before the check stands on it
(`stages.rechecked`):

  * the check of the taken-up walk is the check a run with the check makes on
    the walk's own final surface, in one process at one thread: the same
    verdict, the same lowest internal curvature of the Hessian and the same
    point, bit for bit;
  * a check on a surface built afresh at the walk's minimum (what a take-up
    without the record would stand on: its conventions frozen there) gives
    another lowest curvature.

Each check runs on its own store, so none reads another's displaced forces.

Run: python -m pytest -q tests/test_scheme_b_saddle_take_up.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.photophysics import stages
from tests.photophysics_cases import SCHEME_B_RUN, declaration, run_at_r0


@pytest.fixture
def one_thread():
    """Every BLAS and OpenMP pool at one thread: one surface checked twice is
    then the same bits (pyscf adds threaded partial sums in the order the
    threads finish)."""
    from src.Base.utils.parallel import threads
    if threads.threadpool_limits is None:
        yield
        return
    with threads.threadpool_limits(limits=1):
        yield


def scheme_b(check):
    """The scheme-B declaration of formaldehyde cc-pVDZ in toluene with
    `--saddle-check <check>`."""
    return declaration(*SCHEME_B_RUN, '--saddle-check', str(check))


def checked(run, walked):
    """(the point, the check's record) of `run`'s saddle check of the S1 walk
    `walked` ((minimum, info, root, surface))."""
    mol, _, _, _, record = run.saddle_checked('s1', *walked, 0.0)
    return np.asarray(mol.atom_coords(), float), record


def test_a_taken_up_walk_is_checked_on_the_surface_it_ended_on(tmp_path, one_thread):
    # the seed: S1 walked from R0 without the check, kept as 's1_walked'
    seed = run_at_r0(tmp_path / 'seed', scheme_b(0))
    surface = seed.loop_surface('singlet', seed.mol0, 'R0')
    walked = stages.walked_minimum(seed, 's1', surface, seed.mol0, None)
    assert walked[1]['converged']
    # a run with the check, on the walk's own final surface
    fresh_at, fresh = checked(run_at_r0(tmp_path / 'fresh', scheme_b(1)), walked)

    # the take-up: the stored walk on its restored surface
    taker = run_at_r0(tmp_path / 'seed', scheme_b(1))
    assert stages.rechecked(taker, ('s1',)) == {}
    held = taker.walked('s1')
    assert np.array_equal(held[0].atom_coords(), walked[0].atom_coords())
    taken_at, taken = checked(taker, held)

    # the control: a surface built afresh at the walk's minimum
    rebuilt = run_at_r0(tmp_path / 'rebuilt', scheme_b(1))
    at = walked[0]
    control_at, control = checked(rebuilt, (at, walked[1], walked[2],
                                            rebuilt.loop_surface('singlet', at, 'minimum')))

    lowest = [r['first']['lowest_curvature'] for r in (fresh, taken, control)]
    print(f'lowest curvature fresh / taken up / rebuilt: {lowest}; '
          f'status {fresh["status"]} / {taken["status"]} / {control["status"]}')
    assert taken['status'] == fresh['status']
    assert lowest[1] == lowest[0]
    assert np.array_equal(taken_at, fresh_at)
    assert lowest[2] != lowest[0]
