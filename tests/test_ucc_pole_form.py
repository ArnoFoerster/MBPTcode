"""diagonal_root (tests/pole_form_root.py) of a PoleForm (src/SingleReference/CC/ucc/folded.py) on random one-orbital pole forms, no generated code.

With one primary orbital the diagonal equation Omega = S + sum_k w_k^2 / (Omega - lambda_k) is the whole fold, so its
root of largest weight must be the upfolded eigenvalue of largest weight (roots()), and its Z that weight. Covered:
plain random poles, exactly degenerate pole pairs (merged), residues near the floor, S on a pole, no poles at all,
couplings of several Hartree that put the heaviest root far outside the first search window (found by the search over
every interval), and an orbital with no root of weight 1/2, which is flagged.
"""
import numpy as np
import pytest

from src.Base.numerics.constants import UCC_FOLD_ROOT_TOL
from src.SingleReference.CC.ucc.folded import PoleForm
from tests.pole_form_root import DiagonalRootLight, diagonal_root

#: the bracketed root against the upfolded eigenvalue (Ha), and its weight
ROOT_TOL = 10 * UCC_FOLD_ROOT_TOL
WEIGHT_TOL = 1e-8
KINDS = ('random', 'degenerate', 'tiny_residues', 'on_a_pole')


def pole_form(kind, rng):
    n = int(rng.integers(1, 120))
    poles = rng.uniform(-3.0, 3.0, n)
    w = rng.normal(0.0, 0.08, n)
    s0 = float(rng.uniform(-1.0, 1.0))
    if kind == 'degenerate':
        poles = np.concatenate([poles, poles[: n // 2]])
        w = np.concatenate([w, rng.normal(0.0, 0.08, n // 2)])
    elif kind == 'tiny_residues':
        w[rng.random(n) < 0.7] *= 1e-9
    elif kind == 'on_a_pole':
        s0 = float(poles[0])
    return PoleForm(np.array([[s0]]), poles, w[None, :], UCC_FOLD_ROOT_TOL)


# a light diagonal root is flagged (tested below); here only the root itself is compared
@pytest.mark.filterwarnings('ignore::tests.pole_form_root.DiagonalRootLight')
@pytest.mark.parametrize('kind', KINDS)
def test_diagonal_root_is_the_heaviest_upfolded_root(kind):
    rng = np.random.default_rng(KINDS.index(kind))
    for _ in range(25):
        form = pole_form(kind, rng)
        roots, weights = form.roots()
        k = int(np.argmax(weights))
        root, z = diagonal_root(form, 0)
        assert abs(root - roots[k]) < ROOT_TOL and abs(z - weights[k]) < WEIGHT_TOL


def test_no_poles_is_the_static_energy():
    form = PoleForm(np.array([[0.3]]), np.zeros(0), np.zeros((1, 0)), UCC_FOLD_ROOT_TOL)
    root, z = diagonal_root(form, 0)
    assert abs(root - 0.3) < ROOT_TOL and z == 1.0


@pytest.mark.filterwarnings('ignore::tests.pole_form_root.DiagonalRootLight')
def test_strong_coupling_finds_the_heaviest_root_outside_the_window():
    rng = np.random.default_rng(7)
    for _ in range(20):
        n = 200
        form = PoleForm(np.array([[0.0]]), rng.uniform(-6.0, 6.0, n), rng.normal(0.0, 0.5, (1, n)), UCC_FOLD_ROOT_TOL)
        roots, weights = form.roots()
        k = int(np.argmax(weights))
        root, z = diagonal_root(form, 0)
        assert abs(root - roots[k]) < ROOT_TOL and abs(z - weights[k]) < WEIGHT_TOL


def test_an_orbital_without_a_quasiparticle_root_is_flagged():
    """Two poles at +-0.1 Ha coupled by 1 Ha split the orbital: no root holds half of it."""
    form = PoleForm(np.array([[0.0]]), np.array([-0.1, 0.1]), np.ones((1, 2)), UCC_FOLD_ROOT_TOL)
    with pytest.warns(DiagonalRootLight):
        root, z = diagonal_root(form, 0)
    roots, weights = form.roots()
    assert z < 0.5 and abs(z - weights.max()) < WEIGHT_TOL
    assert [f['flag'] for f in form.numerical_flags] == ['ucc_fold_diagonal_root_light']
