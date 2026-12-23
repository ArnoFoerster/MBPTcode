"""solve_harmonic: interior eigenpairs just below a shift by harmonic Ritz extraction.

From start vectors near the wanted eigenvectors (as the UCC satellite irreps are started) it converges to the roots
nearest below the shift of the projected block, through restarts, and every vector stays in the projected space, at
any BLAS thread count. harmonic_gap_probe flags a converged set that skips a root nearer the shift and flags nothing
when the set is the nearest one.

Fewer roots below the shift than asked for come back as fewer roots, never filled up from the top of the spectrum, each
converged by its own residual whether or not the search for more finished; fewer independent start vectors than roots are completed by unit vectors.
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


def _short_solve(noise=0.05, **numerics):
    """Three roots below the shift, five asked for, on a block larger than the Davidson space."""
    A, mask, rng = _block_matrix(80, 3)
    w, U, in_block = _eigh(A, mask)
    inside = np.flatnonzero(in_block)
    shift = 0.5 * (w[inside[2]] + w[inside[3]])
    x0 = [U[:, j] + noise * mask * rng.standard_normal(len(w)) for j in inside[:3]]
    x0 += [mask * rng.standard_normal(len(w)) for _ in range(2)]
    ucc = UCCNumerics(satellite_max_subspace=12, **numerics)
    return solve_harmonic(lambda x: A @ x, np.diag(A), x0, shift, 5, ucc, project=lambda x: x * mask), w[inside], shift


def test_fewer_roots_below_the_shift_come_back_as_fewer():
    (conv, e, X, res), w, shift = _short_solve()
    assert len(conv) == len(e) == len(X) == len(res) == 3
    assert conv.all() and np.all(e < shift)
    assert np.allclose(np.sort(e), w[:3], atol=1e-9)


def test_the_roots_of_a_short_set_converge_on_their_own_residuals():
    # three iterations: enough for exact start vectors, not for the noisy ones nor for the top of the spectrum
    (conv, e, _, _), w, _ = _short_solve(noise=0.0, satellite_max_cycle=3)
    assert len(e) == 3 and conv.all()
    assert np.allclose(np.sort(e), w[:3], atol=1e-9)
    (conv, e, X, _), _, shift = _short_solve(satellite_max_cycle=2)
    assert len(conv) == len(e) == len(X) <= 3
    assert not conv.any() and np.all(e < shift)


def test_every_root_below_the_shift_of_a_space_with_an_oblique_projection():
    """The projection onto the solved space is not orthogonal and the operator is symmetric in that space only, as for
    the doublets of a spin-orbital matrix. With every root below the shift asked for, the subspace grows to the whole
    solved space and stays inside it."""
    n, dim, k = 60, 44, 15
    rng = np.random.default_rng(1)
    Q = np.linalg.qr(rng.standard_normal((n, dim)))[0]
    C = np.linalg.qr(np.column_stack([Q, rng.standard_normal((n, n - dim))]))[0][:, dim:]
    P = Q @ (Q.T + rng.standard_normal((dim, n - dim)) @ C.T)
    np.testing.assert_allclose(P @ P, P, atol=1e-12)
    w = np.concatenate([np.linspace(-3.0, -0.3, k), np.linspace(0.3, 4.0, dim - k)])
    U = np.linalg.qr(rng.standard_normal((dim, dim)))[0]
    A = Q @ (U * w) @ U.T @ Q.T @ P
    seen = []

    def matvec(x):
        seen.append(x.copy())
        return A @ x

    starts = list((Q @ (U[:, :k] + 1e-2 * rng.standard_normal((dim, k)))).T)
    # directions almost in the space: at unit length the rounding in what is left of them is 1e-11 to 1e-9
    starts += [starts[j] + eps * Q @ U[:, k + j] for j, eps in enumerate((1e-5, 1e-6, 1e-7, 1e-7))]
    conv, e, X, _ = solve_harmonic(matvec, np.diag(A), starts, 0.0, k, UCCNumerics(), project=lambda x: P @ x)
    seen, X = np.array(seen).T, np.array(X).T
    assert seen.shape[1] <= dim
    assert np.abs(seen - Q @ (Q.T @ seen)).max() < 1e-12
    assert np.abs(seen.T @ seen - np.eye(seen.shape[1])).max() < 1e-12
    assert conv.all() and len(e) == k
    # a residual of 1e-5 over gaps of 0.19: 1e-9 in an eigenvalue, 1e-4 in a vector
    np.testing.assert_allclose(np.sort(e), w[:k], atol=1e-8)
    assert np.abs(X.T @ X - np.eye(k)).max() < 1e-3


@pytest.mark.parametrize('d, wanted, found', [([-1.0, 5.0, 10.0], 2, [-1.0]), ([-1.0, -2.0, 10.0], 5, [-2.0, -1.0]),
                                              ([5.0, 10.0], 1, [])])
def test_a_space_smaller_than_the_request(d, wanted, found):
    d = np.array(d)
    conv, e, X, _ = solve_harmonic(lambda x: d * x, d, list(np.eye(len(d))), 0.0, wanted, UCCNumerics())
    assert conv.all() and len(X) == len(e)
    np.testing.assert_allclose(np.sort(e), found, atol=1e-12)


@pytest.mark.parametrize('starts', [[29, 28], [29, 29, 28, 28], []])
def test_fewer_independent_starts_than_roots(starts):
    n, k = 60, 4
    off = np.random.default_rng(0).standard_normal((n, n))
    A = np.diag(np.arange(n) - 29.5) + 0.05 * (off + off.T)
    w = np.linalg.eigvalsh(A)
    conv, e, X, _ = solve_harmonic(lambda x: A @ x, np.diag(A), [np.eye(n)[j] for j in starts], 0.0, k, UCCNumerics())
    assert conv.all() and len(e) == k
    np.testing.assert_allclose(np.sort(e), w[w < 0.0][-k:], atol=1e-9)
    for theta, x in zip(e, X):
        assert np.linalg.norm(A @ x - theta * x) < 1e-4


def test_gap_probe_of_a_whole_set_sees_a_root_below_it():
    A, mask, _ = _block_matrix(80, 3)
    w, U, in_block = _eigh(A, mask)
    inside = np.flatnonzero(in_block)
    shift = 0.5 * (w[inside[2]] + w[inside[3]])

    def probe(idx, whole):
        idx = np.asarray(idx, dtype=int)
        X = [U[:, j] * mask for j in idx]
        res = np.array([np.linalg.norm(A @ x - w[j] * x) for j, x in zip(idx, X)])
        return harmonic_gap_probe(lambda x: A @ x, np.diag(A), shift, w[idx], X, res, UCCNumerics(),
                                  project=lambda x: x * mask, whole=whole)

    # the lowest root is left out: outside the window of a set of the nearest, inside that of a set of all
    assert not probe(inside[1:3], False)['missed']
    found = probe(inside[1:3], True)
    assert found['missed'] and abs(found['value'] - w[inside[0]]) <= found['residual'] + 1e-9
    assert not probe(inside[:3], True)['missed']
    # an empty set that claims to be all of them
    assert probe([], True)['missed'] and not probe([], False)['missed']
