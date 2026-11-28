"""The solvation loop's SCF stops at the floor of its orbital gradient
(src.Base.pyscf.scf_convergence.GradientFloorStop, installed by
src.gradients.state_models.HFState) and names it 'scf_grad_floor'.

A large mean field on a fitted exchange and a quadrature grid can hold its
orbital gradient |g| on a flat floor a few times above a tight conv_tol_grad
for the rest of its cycle cap. The stop accepts such a loop when its last
SCF_GRAD_FLOOR_CYCLES cycles have |g| < SCF_GRAD_FLOOR_FACTOR x
conv_tol_grad and |dE| < SCF_GRAD_FLOOR_FACTOR x conv_tol, with no drop of
|g| below SCF_GRAD_FLOOR_DROP x its smallest value before them.

1. The rule on given cycles: a floor is accepted after the window, a loop
   still converging is not, a floor far above the tolerance is not, a floor
   with |dE| above its bound is not, and pyscf's extra cycle keeps its own
   test.
2. HFState on a mean field whose reported |g| carries a floor of 3e-9
   (conv_tol_grad 1e-9): the SCF stops well inside its cycle cap,
   converged, flagged 'scf_grad_floor' (not 'scf_not_converged'), and its
   SCFHistory run carries the |g| it stopped at.
3. The same mean field with a floor of 1e-6 runs out its cycles and is
   flagged 'scf_not_converged', with its last |g| and dE in the message.
4. Over two simulated ranks the floor stop leaves the loop in the same
   cycle on every rank (pyscf's kernel under `distributed_mean_field`).
5. The photophysics stage record counts the floor-accepted loop SCFs and
   keeps the largest |g| among them.

Water cc-pVDZ, density-fitted RHF in a fixed field along z. The floor is a
deterministic vector of the given norm added to the orbital gradient pyscf
measures each cycle (`get_grad`), so the SCF itself converges and only the
gradient it reports stalls.

Run: python -m pytest tests/test_scf_grad_floor.py
"""
import os
import sys
import warnings
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (SCF_GRAD_FLOOR_CYCLES,
                                         SCF_GRAD_FLOOR_FACTOR)
from src.Base.pyscf.scf_convergence import GradientFloorStop, SCFHistory
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.gradients.state_models import HFState
from src.photophysics import stages
from tests.photophysics_cases import run_of

ATOMS = 'O 0.02 -0.01 0.1173; H 0 0.7572 -0.4692; H 0.03 -0.7472 -0.4792'
CONV_TOL, GRAD_TOL, MAX_CYCLE = 1e-10, 1e-9, 60


#: a logger target that prints nothing (pyscf's `logger.debug`)
QUIET = SimpleNamespace(verbose=0, stdout=sys.stdout)


def feed(stop, cycles, conv_tol=CONV_TOL, grad_tol=GRAD_TOL):
    """The stop's answer at each of `cycles` [(dE, |g|)], as pyscf calls it,
    up to and including the first True; then pyscf's extra cycle."""
    e, answers = -1.0, []
    for k, (d_e, g) in enumerate(cycles):
        envs = dict(cput0=(0.0, 1.0), cycle=k, e_tot=e + d_e, last_hf_e=e,
                    norm_gorb=g, conv_tol=conv_tol, conv_tol_grad=grad_tol,
                    mf=QUIET)
        e += d_e
        answers.append(stop(envs))
        if answers[-1]:
            envs = dict(envs, conv_tol=10 * conv_tol, conv_tol_grad=3 * grad_tol)
            return answers, stop(envs)
    return answers, None


def descent(n, rate=0.3, g0=1e-2):
    """n cycles of a loop converging by `rate` a cycle; descent(12) ends at
    |g| 1.8e-8, above the floor stop's reach."""
    return [(-1e-3 * rate ** k, g0 * rate ** k) for k in range(n)]


def test_the_rule_on_given_cycles():
    rng = np.random.default_rng(7)
    # a floor at 3 x tol after a descent: accepted once the window has seen it
    plateau = [(1e-12 * rng.uniform(-1, 1), 3e-9 * rng.uniform(0.8, 1.2))
               for _ in range(40)]
    stop = GradientFloorStop()
    answers, extra = feed(stop, descent(12) + plateau)
    assert answers[-1] and extra
    assert stop.fired is not None
    assert len(answers) <= 12 + 3 * SCF_GRAD_FLOOR_CYCLES
    # a floor 1000 x tol is no floor stop
    stop = GradientFloorStop()
    answers, _ = feed(stop, descent(12) + [(1e-12, 1e-6)] * 40)
    assert not any(answers) and stop.fired is None
    # a floor in |g| whose |dE| stays above factor x conv_tol is not either
    stop = GradientFloorStop()
    answers, _ = feed(stop, descent(12) + [(5e-9, 3e-9)] * 40)
    assert not any(answers) and stop.fired is None
    # a loop still lowering |g| by 30% a cycle below factor x tol runs on to
    # pyscf's own test
    slow = [(-1e-12, 9e-9 * 0.7 ** k) for k in range(12)]
    stop = GradientFloorStop()
    answers, extra = feed(stop, descent(12) + slow)
    assert answers[-1] and extra and stop.fired is None
    assert stop.seen[-1][2] < GRAD_TOL
    assert len(answers) == 12 + 8          # 9e-9 * 0.7**7 < 1e-9 < 9e-9 * 0.7**6


def floored(level):
    """A density-fitted RHF factory whose reported orbital gradient carries a
    deterministic vector of norm level x U(0.8, 1.2) each call."""
    def make(mol):
        mf = scf.RHF(mol).density_fit(auxbasis='cc-pvdz-jkfit')
        mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = CONV_TOL, GRAD_TOL, MAX_CYCLE
        SCFHistory().attach(mf)
        plain, calls = mf.get_grad, [0]

        def get_grad(mo_coeff, mo_occ, fock=None):
            g = plain(mo_coeff, mo_occ, fock)
            calls[0] += 1
            rng = np.random.default_rng(calls[0])
            v = rng.standard_normal(g.shape)
            return g + v * (level * rng.uniform(0.8, 1.2) / np.linalg.norm(v))
        mf.get_grad = get_grad
        return mf
    return make


def molecule():
    return gto.M(atom=ATOMS, basis='cc-pvdz', verbose=0)


def field(mol):
    return 0.01 * mol.intor('int1e_r')[2]


def names(result):
    return [f['flag'] for f in result.info['flags']]


def test_a_floor_near_the_tolerance_is_accepted_and_flagged():
    mol = molecule()
    state = HFState(mol, floored(3 * GRAD_TOL))
    with pytest.warns(RuntimeWarning, match='stalled at'):
        r = state(field(mol), 0.0)
    assert state.mf.converged
    assert names(r) == ['scf_grad_floor']
    assert state.mf.cycles < MAX_CYCLE // 2
    run = state.mf.callback.runs[-1]
    g = run['grad_floor']
    assert 2e-9 < g < SCF_GRAD_FLOOR_FACTOR * GRAD_TOL
    assert state.mf.callback.summary()[-1]['grad_floor'] == g
    # a second call (another field) starts the stop afresh
    with pytest.warns(RuntimeWarning, match='stalled at'):
        r2 = state(1.01 * field(mol), 0.0)
    assert names(r2) == ['scf_grad_floor']


def test_a_floor_far_above_the_tolerance_is_not_converged():
    mol = molecule()
    state = HFState(mol, floored(1e-6))
    with pytest.warns(RuntimeWarning, match='did not converge'):
        r = state(field(mol), 0.0)
    assert not state.mf.converged
    assert names(r) == ['scf_not_converged']
    assert '|g|' in r.info['flags'][0]['message']
    assert state.mf.callback.runs[-1].get('grad_floor') is None


def test_the_floor_stop_over_two_ranks():
    warnings.simplefilter('ignore')

    def one(comm):
        m = molecule()
        state = HFState(m, floored(3 * GRAD_TOL))
        r = state(field(m), 0.0)
        return (bool(state.mf.converged), names(r), int(state.mf.cycles),
                state._floor.fired[0], r.energy)

    results = run_simulated(one, 2)
    assert results[0] == results[1]
    converged, flags, cycles, fired, _ = results[0]
    assert converged and flags == ['scf_grad_floor'] and cycles < MAX_CYCLE // 2
    assert fired == cycles


def test_the_stage_record_counts_the_floor_and_its_largest_gradient(tmp_path):
    run = run_of(tmp_path)

    def stage(run_):
        for g in (2.5e-9, 7.3e-9):
            history = SCFHistory()
            history.runs.append({'phase': 'diis', 'cycles': [], 'converged': True,
                                 'grad_floor': g})
            run_.histories.append(history)
            flag('scf_grad_floor', f'stalled at |g| {g:.2e}', RuntimeWarning)
        run_.write('s0', {'coords_bohr': run_.mol_in.atom_coords(),
                          'numerical_flags': {}})
        return run_.read('s0')
    with pytest.warns(RuntimeWarning, match='stalled at'):
        record = stages.flag_scfs(run, 's0', stage)
    assert record['scf_grad_floor'] == {'scfs': 2, 'max_grad_norm': 7.3e-9}
    assert len(record['numerical_flags']['scf_grad_floor']) == 2
    assert 'scf_not_converged' not in record['numerical_flags']
