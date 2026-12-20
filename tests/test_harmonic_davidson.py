"""solve_harmonic: interior eigenpairs just below a shift by harmonic Ritz extraction.

From start vectors near the wanted eigenvectors (as the UCC satellite irreps are started) it converges to the roots
nearest below the shift of the projected block, through restarts, and every vector stays in the projected space, at
any BLAS thread count. harmonic_gap_probe flags a converged set that skips a root nearer the shift and flags nothing
when the set is the nearest one.
"""
import numpy as np
import pytest
from threadpoolctl import threadpool_info, threadpool_limits

from src.Base.numerics.numerics import UCCNumerics
from src.Solvers.davidson import harmonic_gap_probe, solve_harmonic


def _block_matrix(n, seed):
    """A symmetric matrix that commutes with a 0/1 mask (an irrep), and the mask."""
    rng = np.random.default_rng(seed)
    A = np.diag(np.sort(rng.uniform(-30.0, 30.0, n))) + 0.01 * rng.standard_normal((n, n))
    A = 0.5 * (A + A.T)
    mask = np.ones(n)
    mask[::7] = 0.0
    return A * np.outer(mask, mask) + A * np.outer(1 - mask, 1 - mask), mask, rng


def _eigh(A, mask):
    """Eigenpairs with each vector's largest element positive (eigh's signs depend on the thread count), and which
    vectors lie in the mask's block."""
    w, U = np.linalg.eigh(A)
    U = U * np.sign(U[np.argmax(np.abs(U), axis=0), np.arange(len(w))])
    return w, U, np.abs(U[mask == 0]).max(axis=0) < 1e-12


def _near_solve(A, mask, rng, shift, k, noise=0.05):
    w, U, in_block = _eigh(A, mask)
    wanted = np.flatnonzero(in_block & (w < shift))[::-1][:k]
    x0 = [U[:, j] + noise * mask * rng.standard_normal(len(w)) for j in wanted]
    # six vectors per root: four start vectors and up to four corrections an iteration restart it within a few
    ucc = UCCNumerics(satellite_max_subspace=12)
    return solve_harmonic(lambda x: A @ x, np.diag(A), x0, shift, k, ucc, project=lambda x: x * mask), w[wanted], ucc


@pytest.mark.parametrize('seed, shift, k', [(0, 0.1, 4), (1, 0.1, 8), (2, 5.0, 6)])
def test_near_starts_give_the_roots_nearest_below_the_shift(seed, shift, k):
    A, mask, rng = _block_matrix(300, seed)
    (conv, e, X, res), nearest, ucc = _near_solve(A, mask, rng, shift, k)
    assert conv.all() and np.all(res < ucc.satellite_residual_tol)
    assert np.allclose(np.sort(e), np.sort(nearest), atol=1e-9)
    for x in X:
        assert np.linalg.norm(x[mask == 0]) == 0.0


def test_the_nearest_set_does_not_depend_on_the_thread_count():
    # the thread counts this process may use (the run's booking caps it; the gates run the file at 1, 2, 4 and 8)
    most = max([p['num_threads'] for p in threadpool_info()] + [1])
    found = []
    for threads in sorted({t for t in (1, 2, 4, 8) if t <= most} | {most}):
        with threadpool_limits(limits=threads):
            A, mask, rng = _block_matrix(300, 0)
            (conv, e, _, _), nearest, _ = _near_solve(A, mask, rng, 0.1, 4)
        assert conv.all() and np.allclose(np.sort(e), np.sort(nearest), atol=1e-9), threads
        found.append(np.sort(e))
    assert all(np.allclose(f, found[0], atol=1e-9) for f in found)


def test_gap_probe_sees_a_skipped_root_and_nothing_else():
    A, mask, _ = _block_matrix(300, 0)
    shift, k = 0.1, 4
    ucc = UCCNumerics()
    w, U, in_block = _eigh(A, mask)
    below = np.flatnonzero(in_block & (w < shift))[::-1]

    def probe(idx, numerics=ucc):
        # exact eigenpairs of the block, with their (round-off) residual norms
        X = [U[:, j] * mask for j in idx]
        res = np.array([np.linalg.norm(A @ x - w[j] * x) for j, x in zip(idx, X)])
        return harmonic_gap_probe(lambda x: A @ x, np.diag(A), shift, w[idx], X, res, numerics,
                                  project=lambda x: x * mask)

    # a set that skips the root nearest the shift, and one that skips an inner root: the probe finds the skipped root
    for skip in (0, 2):
        found = probe(np.delete(below[:k + 1], skip))
        assert found['missed'] and abs(found['value'] - w[below[skip]]) <= found['residual'] + 1e-9, skip
    # the nearest set: nothing inside its window
    assert not probe(below[:k])['missed']
    assert probe(below[:k], UCCNumerics(harmonic_gap_probe_cycles=0))['products'] == 0
