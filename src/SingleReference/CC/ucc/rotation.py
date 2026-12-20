"""Semicanonical orbitals and the orbital-rotation step shared by IP-UCC2 and IP-UCC3.

The orbitals of the determinant spanned by the first `nocc` columns of U are made semicanonical (the Fock operator
diagonal in the occupied block and in the virtual block), and the occupied-virtual rotation that removes the singles
residual is taken in the semicanonical basis with the orbital-energy denominators.
"""
import numpy as np
from scipy.linalg import eigh, expm


def semicanonicalize(U, h1, eri, nocc):
    """Semicanonical orbitals of the determinant of U's first nocc orbitals: (U V, V^T F V, occupied energies,
    virtual energies), F the Fock operator of that determinant in the orbitals U, V the block-diagonal eigenvectors of
    its occupied and virtual blocks. h1 and eri are the core Hamiltonian and the (pq|rs) integrals in the basis of U's
    rows."""
    o = nocc
    D = U[:, :o] @ U[:, :o].T
    f = (h1 + 2 * np.einsum('pqrs,rs->pq', eri, D, optimize=True)
         - np.einsum('prsq,rs->pq', eri, D, optimize=True))
    fr = U.T @ f @ U
    eo, vo = eigh(fr[:o, :o])
    ev, vv = eigh(fr[o:, o:])
    V = np.zeros_like(fr)
    V[:o, :o], V[o:, o:] = vo, vv
    return U @ V, V.T @ fr @ V, eo, ev


def rotate(U, r1, eo, ev):
    """U expm(K) for the occupied-virtual rotation K that the singles residual r1 (virtual, occupied) asks for in
    semicanonical orbitals with energies eo and ev."""
    n, o = U.shape[0], eo.size
    K = np.zeros((n, n))
    K[o:, :o] = -r1 / (ev[:, None] - eo[None, :])
    K[:o, o:] = -K[o:, :o].T
    return U @ expm(K)
