"""The window quasiparticle equation and the settings of the semicanonical mode.

`solve_window_qp` follows the eigenvalue of M(w) = diag(e) + Sigma(w) on a
window of levels by Newton. On a model pole sum Sigma_pq(w) = sum_k
R_pk R_qk / (w - P_k): the root is a fixed point (an eigenvalue of M at w
equals w, its eigenvector carries the level), a one-level window is the
diagonal equation that `find_qp_root` solves on the same poles (root and Z),
and a run out of steps keeps its last value with `QPWindowNotConverged` and
the flag 'qp_window_not_converged'. The `QPNumerics` fields of the window
problem (f_ov, static_update, the window rule) refuse unknown values and leave
the identity of every Numerics at their defaults what it was.

Run: python tests/test_window_qp.py
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.Base.numerical_flags import collecting
from src.Base.numerics.numerics import Numerics, QPNumerics
from src.Solvers import qp_equation
from src.Solvers.qp_equation import (PoleSum, QPWindowNotConverged, find_qp_root,
                                     solve_window_qp)

LEVELS = np.array([-0.55, -0.48, -0.40, 0.12, 0.20])
RNG = np.random.default_rng(7)
POLES = np.concatenate([np.linspace(-1.6, -0.9, 9), np.linspace(0.7, 1.5, 9)])
RES = 0.08 * RNG.standard_normal((len(LEVELS), len(POLES)))


def model_sigma(w):
    d = 1.0 / (w - POLES)
    return (RES * d) @ RES.T, -(RES * d ** 2) @ RES.T


@pytest.mark.parametrize('level', range(len(LEVELS)))
def test_root_is_an_eigenvalue_carrying_its_level(level):
    w, z = solve_window_qp(LEVELS, model_sigma, level)
    vals, vecs = np.linalg.eigh(np.diag(LEVELS) + model_sigma(w)[0])
    k = int(np.argmax(vecs[level] ** 2))
    assert abs(vals[k] - w) < 1e-10
    assert 0.0 < z <= 1.0


@pytest.mark.parametrize('level', range(len(LEVELS)))
def test_one_level_window_is_the_diagonal_equation(level):
    def one(w):
        s, ds = model_sigma(w)
        return s[level:level + 1, level:level + 1], ds[level:level + 1, level:level + 1]
    w, z = solve_window_qp(LEVELS[level:level + 1], one, 0)
    got = find_qp_root(PoleSum(RES[level] ** 2, POLES, LEVELS[level]), LEVELS[level])
    assert abs(w - got.w) < 1e-10
    assert abs(z - got.z) < 1e-8


def test_out_of_steps_is_flagged(monkeypatch):
    monkeypatch.setattr(qp_equation, 'QP_WINDOW_MAX_ITER', 1)
    flags = []
    with collecting(flags), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        solve_window_qp(LEVELS, model_sigma, 2)
    assert any(issubclass(c.category, QPWindowNotConverged) for c in caught)
    assert 'qp_window_not_converged' in [f['flag'] for f in flags]


def test_settings_are_checked():
    for bad in (dict(f_ov='semicanonical'), dict(static_update='full'),
                dict(matrix_levels=0), dict(matrix_valence=-1.0)):
        with pytest.raises(ValueError):
            QPNumerics(**bad)


def test_identity_at_the_defaults_is_unchanged():
    base = Numerics().identity()
    assert Numerics(qp={'f_ov': 'none', 'static_update': 'none'}).identity() == base
    assert Numerics(qp={'f_ov': 'rotated'}).identity() != base
    assert (Numerics(qp={'f_ov': 'rotated', 'static_update': 'dlin'}).identity()
            != Numerics(qp={'f_ov': 'rotated'}).identity())


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
