"""The quasiparticle set over more ranks than twice its contour frequencies:
each frequency's owner shares it with the ranks after it, which take their
part of the states (`space_time.team_frequencies`,
`shared_with_helpers`).

WHAT BREAKS IF THIS FAILS. The forward contraction and the reverse pass split
over the contour frequencies alone, so past one rank a frequency the other
ranks waited: a 70-atom emitter on 64 ranks with 32 frequencies held the QP
set at its 4-node time. Each group's members now solve states in turn; the
forward entries are each computed on one rank and the owner adds the
helpers' chi0_bar terms in state order, so every output is the one-rank
result.

Water, cc-pVDZ, RHF, 4 Gauss-Legendre frequencies, four states with the
explicit residue route, and once with two of them joined by an off-diagonal
pair (a subspace, which stays with the owner): on 8, 9 and 12 simulated ranks
(team 2, 2 with an idle rank, 3) the eps^QP values, eps_bar, X_bar and D_bar are the serial
call's on every rank, and the helpers really took states; on one simulated
rank they are the serial call's bit for bit.

The bar. The explicit residue route holds its particle-hole pair columns over
the ranks and reduces each state's chi0 and adjoints over them, so past one
rank its outputs are the serial ones up to that summation order, a few ulp,
and on one rank the serial bits (`qp_set_gradient`'s contract). Under the
recording BLAS a run on several ranks is therefore held to PIN_SAME_ULPS ulp
of each output's largest serial magnitude, and a run on one rank, or a route
that does not split over the columns, exactly; under any other BLAS every case
is held to CROSS_PATH_RTOL.

Run: python -m pytest tests/test_qp_frequency_helpers.py
"""
import os
import sys
import threading
import warnings

import numpy as np
import pytest
from pyscf import gto, lib, scf

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import src.SingleReference.GW.contour_deformation as contour_deformation  # noqa: E402
from src.Base.utils.grids.grids import gauss_legendre_grid  # noqa: E402
from src.Base.utils.grids.time_frequency import TimeFrequencyGrid  # noqa: E402
from src.Base.utils.parallel.mpi_grid import distributed  # noqa: E402
from src.Base.utils.parallel.simulated_comm import run_simulated  # noqa: E402
from src.SingleReference.GW.space_time import separable_factors  # noqa: E402
from src.SingleReference.LinearResponse.space_time import (  # noqa: E402
    frequency_team, team_frequencies)
from src.gradients.gwbse.qp_space_time import qp_set_gradient  # noqa: E402
from tests.isdf_test_grid import g1  # noqa: E402
from src.Base.numerics.constants import PIN_SAME_ULPS  # noqa: E402
from tests.pins import CROSS_PATH_RTOL, RECORDING_BLAS, blas_identity  # noqa: E402

WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'
NFREQ = 4
#: the route `qp_set` solves with, whose sums split over the ranks' pair columns
ROUTE = 'explicit'
COLUMN_ROUTES = ('explicit',)


@pytest.fixture(scope='module')
def water():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        lib.num_threads(1)
    mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='cc-pvdz-ri')
    mf.kernel()
    nocc = mol.nelectron // 2
    with distributed(None):
        X, D = separable_factors(mf, mol, auxbasis='cc-pvdz-ri', counts=g1(mol))[:2]
    eps = np.asarray(mf.mo_energy)
    gap = eps[nocc] - eps[nocc - 1]
    nu, wt = gauss_legendre_grid(NFREQ, w0=gap)
    grid = TimeFrequencyGrid.minimax_split(8, 0.5 * gap, eps[-1] - eps[0], nu, wt,
                                           with_sine=False, with_inverse=False)
    return dict(X=X, D=D, eps=eps, nocc=nocc, grid=grid, nu=nu, wt=wt,
                mu=0.5 * (eps[nocc - 1] + eps[nocc]))


def qp_set(w, paired=False):
    """The quasiparticle set's values and adjoints; paired: the first two
    states joined by an off-diagonal pair, as the quasiparticle Hamiltonian
    joins near-degenerate ones (a subspace the owner keeps)."""
    n = w['nocc']
    extra = {}
    if paired:
        nmo = len(w['eps'])
        wc_bar = np.random.default_rng(5).standard_normal((NFREQ, nmo)) * 1e-2
        extra = dict(pairs=[(0, 1, wc_bar)], wc_pairs=[(0, 1)])
    out = qp_set_gradient(w['X'], w['D'], w['eps'], n, w['grid'], w['nu'], w['wt'],
                          [n - 2, n - 1, n, n + 1], np.array([0.3, -1.1, 0.8, 0.45]),
                          mu=w['mu'], residue_route=ROUTE, **extra)
    return [np.asarray(a, float) for a in out]


def test_strided_owners_cover_the_frequencies():
    for size in (8, 9, 12, 64):
        team = frequency_team(NFREQ, size)
        owned = [k for r in range(size) for k in team_frequencies(NFREQ, r, size, team)]
        assert sorted(owned) == list(range(NFREQ)), size
        assert team == size // NFREQ
    assert frequency_team(NFREQ, 7) == 1 and frequency_team(32, 63) == 1


def bar_for(serial, size, exact):
    """What a simulated run on `size` ranks may differ from the serial output
    `serial` by (module docstring, The bar)."""
    scale = max(np.abs(serial).max(initial=0.0), 1e-300)
    if not exact:
        return CROSS_PATH_RTOL * scale
    if size > 1 and ROUTE in COLUMN_ROUTES:
        return PIN_SAME_ULPS * np.finfo(float).eps * scale
    return 0.0


@pytest.mark.parametrize('size,paired', [(1, False), (8, False), (9, False), (12, False),
                                         (8, True)])
def test_helpers_give_the_one_rank_quasiparticle_set(water, size, paired, monkeypatch):
    with distributed(None):
        serial = qp_set(water, paired)
    solved, lock = {}, threading.Lock()
    solver = contour_deformation.screening_solver

    def counted(*args, **kwargs):
        with lock:
            name = threading.current_thread().name
            solved[name] = solved.get(name, 0) + 1
        return solver(*args, **kwargs)
    monkeypatch.setattr(contour_deformation, 'screening_solver', counted)
    out = run_simulated(lambda comm: (threading.current_thread().name, qp_set(water, paired)),
                        size)
    exact = RECORDING_BLAS == blas_identity()
    for name, got in out:
        for a, b in zip(got, serial):
            bar = bar_for(b, size, exact)
            assert np.abs(a - b).max() <= bar, (name, np.abs(a - b).max(), bar)
    if size == 1:
        return
    team = frequency_team(NFREQ, size)
    # every member of a group factorizes its frequency: owners and helpers
    assert sum(1 for n in solved.values() if n) >= NFREQ * team, solved
