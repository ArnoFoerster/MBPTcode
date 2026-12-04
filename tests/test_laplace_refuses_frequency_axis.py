"""The Laplace form of W at a real frequency refuses a grid with no time axis.

chi0 can be summed directly at the imaginary frequencies; the pass then reads
a grid whose "time" axis IS the frequency axis, with the identity as the
transform (method DIRECT_FREQUENCY_METHOD). The Laplace route integrates
proj(tau) against cosh(w tau) over the time quadrature; on such a grid it would
integrate chi0(i nu) over frequencies taken for times, and its own
representation check passes or fails on the same misreading. Both refuse.

What breaks the test: the refusal dropped from `laplace_representation_error`
(it then returns a number, 2e-3 to 1e-2 on a 32-point Gauss-Legendre axis) or
from `LaplaceRealScreening` (it is then built).
"""
import numpy as np
import pytest

from src.Base.utils.grids.grids import gauss_legendre_grid
from src.Base.utils.grids.time_frequency import (DIRECT_FREQUENCY_METHOD,
                                                 TimeFrequencyGrid)
from src.SingleReference.GW.real_screening import LaplaceRealScreening
from src.SingleReference.LinearResponse.space_time import \
    laplace_representation_error

EPS = np.array([-0.9, -0.6, -0.35, 0.18, 0.44, 0.83])
NOCC = 3


def _grids():
    nu, wt = gauss_legendre_grid(32, 0.25)
    direct = TimeFrequencyGrid(nu, wt, nu, wt, cosft_wt=np.eye(len(nu)),
                               method=DIRECT_FREQUENCY_METHOD)
    timed = TimeFrequencyGrid.minimax(16, 0.5, 2.0)
    return direct, timed


def test_the_representation_check_refuses_a_frequency_axis():
    direct, timed = _grids()
    assert np.isfinite(laplace_representation_error(timed, EPS, NOCC, 0.05))
    with pytest.raises(ValueError, match='time axis is the frequency axis'):
        laplace_representation_error(direct, EPS, NOCC, 0.05)


def test_the_laplace_screening_refuses_a_frequency_axis():
    direct, timed = _grids()
    naux = 4
    LaplaceRealScreening(np.zeros((len(timed.tau_points), naux, naux)), timed,
                         EPS, NOCC)
    with pytest.raises(ValueError, match='time axis is the frequency axis'):
        LaplaceRealScreening(np.zeros((len(direct.tau_points), naux, naux)),
                             direct, EPS, NOCC)
