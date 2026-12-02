"""A quasiparticle a scan cell hides beside a pole of Sigma is found.

A self-energy known pointwise is bracketed on a grid (`SampledEquation`).
One cell can hold a quasiparticle, a pole of Sigma and a satellite on the
pole's far side: f changes sign across the cell as a whole, so it is one
bracket, and its refinement lands on one root. When it lands on the
satellite, the quasiparticle is gone from the scan. The sum rule of a
positive-weight Sigma (the weights of its roots add up to one) shows it:
the window's roots leave more weight than the largest of them and than
QP_WINDOW_Z_MIN, so a quasiparticle is missing, and the satellite cells
nearest it are scanned finer (`SampledEquation._hidden_beside`).

The model: Sigma = 0.05/(w + 2) + 1e-5/(w - 0.026), a = 0, the window
[lo, lo + 1] Ha on 41 points (25 mHa cells). Its roots are 22.14 mHa
(Z 0.594) and 28.56 mHa (Z 0.394) beside the pole at 26 mHa. For lo =
-0.486, one cell holds both and its bracket refines to the satellite. The
case it stands for is formaldehyde/cc-pVDZ, PBE0 in toluene, explicit
orbital 13 (`test_qp_root_hidden_formaldehyde_toluene`).
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.Base.numerics.constants import QP_WINDOW_Z_MIN
from src.Solvers.qp_equation import PoleSum, SampledEquation, find_qp_root

NUM, POL, A = np.array([0.05, 1e-5]), np.array([-2.0, 0.026]), 0.0


def scan(lo):
    f = lambda w: w - A - float(np.sum(NUM / (w - POL)))
    fp = lambda w: 1.0 + float(np.sum(NUM / (w - POL) ** 2))
    return SampledEquation(f, fp, tol=1e-12, positive_weight=True,
                           n_omega=41, windows=[(lo, lo + 1.0)])


def exact():
    poles = PoleSum(NUM, POL, A, 1e-13)
    roots = [(w, z) for m in range(-1, poles.n) for w, z in poles.solve(m)]
    qp = max(roots, key=lambda wz: wz[1])
    sat = min((r for r in roots if r is not qp), key=lambda wz: abs(wz[0] - qp[0]))
    return qp, sat


def test_the_premise_one_cell_brackets_the_satellite_alone():
    """The grid's own brackets, each refined once, hold the satellite and
    not the quasiparticle."""
    qp, sat = exact()
    assert qp[1] > QP_WINDOW_Z_MIN > sat[1]
    source = scan(-0.486)
    roots = [w for b in source.brackets(-0.486, 0.514)[0]
             for w, _ in source._solve_one(b)]
    assert any(abs(w - sat[0]) < 1e-9 for w in roots)
    assert not any(abs(w - qp[0]) < 1e-9 for w in roots)


@pytest.mark.parametrize('lo', [-0.49, -0.486, -0.484, -0.48])
def test_the_reference_finds_the_hidden_quasiparticle(lo):
    qp, _ = exact()
    got = find_qp_root(scan(lo), A)
    assert abs(got.w - qp[0]) < 1e-9 and abs(got.z - qp[1]) < 1e-6
    assert got.quasiparticle


@pytest.mark.parametrize('lo', [-0.486, -0.484, -0.48])
def test_a_followed_satellite_gives_way_to_the_hidden_quasiparticle(lo):
    """Followed from the satellite, the root kept is the quasiparticle the
    cell hid, and the switch says so (`QPRoot.switched`)."""
    qp, sat = exact()
    got = find_qp_root(scan(lo), A, follow=(sat[0], None))
    assert abs(got.w - qp[0]) < 1e-9
    assert got.switched is not None and abs(got.switched[0] - sat[0]) < 1e-9
