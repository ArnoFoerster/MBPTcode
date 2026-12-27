"""Orthonormal bases: one extended by candidate vectors (Gram-Schmidt, twice), and the real one of a complex span that is
closed under complex conjugation."""
import numpy as np

from src.Base.numerics.constants import KPOINT_TIME_REVERSAL_TOL


def extend_orthonormal(B, cand, rtol=None, atol=None, limit=None):
    """Q (n, m), orthonormal and orthogonal to B (n, b, orthonormal): each
    candidate in turn (the columns of an (n, k) array, or a sequence of (n,)
    vectors) with its components along B and the columns kept before it
    removed twice, normalised, and kept while its norm stays above rtol times
    its own or above atol (one of the two must be given); at most limit
    columns."""
    if rtol is None and atol is None:
        raise ValueError('extend_orthonormal needs rtol or atol')
    if isinstance(cand, np.ndarray) and cand.ndim == 2:
        cand = cand.T
    Q = np.empty((B.shape[0], 0))
    for g in cand:
        r = g
        for _ in range(2):
            # r_p - sum_j B_pj (B r)_j - sum_j Q_pj (Q r)_j
            r = r - B @ (B.T @ r) - Q @ (Q.T @ r)
        nr = np.linalg.norm(r)
        if nr > (atol if atol is not None else rtol * np.linalg.norm(g)):
            Q = np.column_stack([Q, r / nr])
        if limit is not None and Q.shape[1] == limit:
            break
    return Q


def real_span(C, S):
    """(nao, n) real orbitals, orthonormal in the metric S, that span the orthonormal orbitals C at a k-point equal to its
    own inverse, where S is real.

    The span is its own conjugate, so it has a real orthonormal basis R, and C = R G with G unitary. The Gram matrix of
    [Re C, Im C] is then [Re G, Im G]^T [Re G, Im G], a projector of rank n: its eigenvectors of eigenvalue 1 combine the
    columns into n real orthonormal orbitals."""
    n = C.shape[1]
    parts = np.hstack([C.real, C.imag])
    weight, q = np.linalg.eigh(parts.T @ S.real @ parts)
    off = float(np.abs(weight - (np.arange(2 * n) >= n)).max(initial=0.0))
    if off > KPOINT_TIME_REVERSAL_TOL:
        raise ValueError(f'the orbitals at a k-point equal to its own inverse do not span a space closed under complex '
                         f'conjugation (deviation {off:.1e}); the mean field breaks time reversal, or is not converged')
    return parts @ q[:, n:]
