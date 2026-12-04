"""The pieces of the ADC(2) seed of the ground-to-excited derivative
coupling (src.gradients.adc.ground_coupling, whose docstring has the
equations): the pseudo-energy f = u1 . t1_2 + u2 . t2 / 2 of a singlet and its
derivatives in the RI factors and the Fock matrix, on whole tensors
(`dense_pieces`, the reference) and on the fold's occupied tiles and ranks
(`tiled_pieces`, the same bits on every rank), as `ee_relaxed_density` holds
the pieces of the excitation gradient.
"""
import numpy as np

from src.Base.numerics.constants import DF_FORCE_PIECES_TILE_ARRAYS, EE_RI_TILE_GB
from src.Base.utils.parallel.mpi_grid import (allgather_ranges, ordered_chain_sum,
                                             reduce_sum)
from src.SingleReference.ADC.eeADC import ee_ri_tiles as _rd
from src.SingleReference.common.df_amplitudes import (PAIR, amplitude_fock,
                                                      doubles_denominator,
                                                      tile_amplitude_fock)

SWAP = (2, 3, 0, 1)


def _sym(G):
    return 0.5 * (G + G.transpose(SWAP))


def dense_pieces(B, eps, nf, nocc, x, Z):
    """(f, gamma (nmo, nmo), Gam (nmo, nmo, naux)) of the pseudo-energy f of
    a singlet (module docstring) on whole tensors: B (nmo, nmo, naux) the
    whitened RI factors of every MO pair, eps the orbital energies, x (no,
    nv) the alpha singles, Z (no, nv, no, nv) the opposite-spin doubles."""
    nmo, naux = B.shape[0], B.shape[2]
    o, v = slice(nf, nocc), slice(nocc, nmo)
    eo, ev = np.asarray(eps[o], float), np.asarray(eps[v], float)
    L, Boo, Bvv = B[o, v], B[o, o], B[v, v]
    I = np.einsum('iaP,jbP->iajb', L, L, optimize=True)
    D = doubles_denominator(eo, ev)
    T = I / D
    tau = 2.0 * T - T.transpose(PAIR)
    dia = eo[:, None] - ev[None, :]
    A = np.einsum('ibjc,abP,jcP->ia', tau, Bvv, L, optimize=True)
    Cc = np.einsum('jakb,jiP,kbP->ia', tau, Boo, L, optimize=True)
    tau1 = (Cc - A) / dia
    Ut = 4.0 * Z - 2.0 * Z.transpose(PAIR)
    f = 2.0 * float(np.sum(x * tau1)) + float(np.sum(T * Ut))
    w = 2.0 * x / dia
    X = np.einsum('ibjc,jcP->ibP', tau, L, optimize=True)
    V = np.einsum('ia,abP->ibP', w, Bvv, optimize=True)
    U = np.einsum('ia,jiP->jaP', w, Boo, optimize=True)
    UV = U - V
    R = np.einsum('ibP,jcP->ibjc', UV, L, optimize=True)
    lam = _sym(2.0 * R - R.transpose(PAIR) + Ut) / D
    GL = (np.einsum('ibjc,ibP->jcP', tau, UV, optimize=True)
          + 2.0 * np.einsum('iajb,jbP->iaP', lam, L, optimize=True))
    g_oo, g_vv = amplitude_fock(lam, T)
    g_oo = g_oo - w @ tau1.T
    g_vv = g_vv + tau1.T @ w
    gamma = np.zeros((nmo, nmo))
    gamma[o, o] = 0.5 * (g_oo + g_oo.T)
    gamma[v, v] = 0.5 * (g_vv + g_vv.T)
    Gam = np.zeros((nmo, nmo, naux))
    Gam[o, v] = GL
    Gam[o, o] = np.einsum('ia,jaP->jiP', w, X, optimize=True)
    Gam[v, v] = -np.einsum('ia,ibP->abP', w, X, optimize=True)
    return f, gamma, Gam


def tiled_pieces(op, y, omega, t1, numerics):
    """(f, (g_oo, g_vv, GL, Goo, X, y)) of dense_pieces on the fold's occupied
    tiles and ranks (a collective over op's ranks, the same bits on every
    rank; the tiles of numerics.layout.tile_gb): the rows of a tile (X, the Fock blocks of its rows, its GL rows)
    are exact under any sum; what a tile adds to every row is summed in tile
    order (ordered_chain_sum). The arrays are those of
    `df_correlation_force_tiled.FactoredDerivatives`, dE/dB_vv factored as
    sum_k y_ka X[(k, b), P]."""
    f_, no, nv, naux = op.f, op.no, op.nv, op.f.naux
    comm = op.comm
    ranks = 1 if comm is None else comm.Get_size()
    rank = 0 if comm is None else comm.Get_rank()
    eo, ev = f_.eo, f_.ev
    tile_gb = numerics.layout.tile_gb or EE_RI_TILE_GB
    L = f_.L                                               # (no nv, naux)
    x = np.sqrt(t1 / 2.0) * np.asarray(y, float).reshape(no, nv)
    dia = eo[:, None] - ev[None, :]
    w = 2.0 * x / dia
    # V = w B_vv from the auxiliary chunks' owners
    VT = np.zeros((naux, no, nv))
    for ch in op.my_chunks:
        p0, p1 = op.chunks[ch]
        Bc = f_.bvv(ch, p0, p1)                            # [a, P, b]
        VT[p0:p1] = np.einsum('ia,aPb->Pib', w, Bc, optimize=True)
    VT = allgather_ranges(VT, op.chunk_ranges, comm)
    V = np.ascontiguousarray(VT.transpose(1, 2, 0)).reshape(no * nv, naux)
    U = np.einsum('ia,Pji->jaP', w, f_.BooP, optimize=True).reshape(no * nv, naux)
    UV = U - V
    BtT = op.dressed(np.asarray(y, float).ravel())
    scale = np.sqrt(t1) / (2.0 * np.sqrt(2.0))
    tiles = _rd.tile_ranges(no, 8.0 * nv * no * nv * DF_FORCE_PIECES_TILE_ARRAYS,
                            tile_gb, ranks)
    X = np.zeros((no * nv, naux))
    fock = _rd.Pass(op, {'g_oo': (no, no), 'g_vv': (nv, nv), 'f2': (1,)})
    running = np.zeros((no * nv, naux))
    for m in range(-(-len(tiles) // ranks)):
        ids = list(range(m * ranks, min((m + 1) * ranks, len(tiles))))
        terms = {}
        for t in ids:
            if t % ranks != rank:
                continue
            k0, k1 = tiles[t]
            terms[t - ids[0]], blk = _tile(op, k0, k1, L, UV, BtT, omega, scale, X)
            fock.add(t, blk)
        running = ordered_chain_sum(terms, [t % ranks for t in ids], comm, running)
        del terms
    del BtT
    reduce_sum(X, comm)
    # (C - A): A's (ab|jc) and C's (ji|kb) contracted through X
    X3 = X.reshape(no, nv, naux)
    VX = np.zeros((no, nv))
    for ch in op.my_chunks:
        p0, p1 = op.chunks[ch]
        Bc = f_.bvv(ch, p0, p1)
        VX += np.einsum('aPb,ibP->ia', Bc, X3[:, :, p0:p1], optimize=True)
    reduce_sum(VX, comm)
    CX = np.einsum('Pji,jaP->ia', f_.BooP, X3, optimize=True)
    tau1 = (CX - VX) / dia
    tot = fock.total()
    g_oo = tot['g_oo'] - w @ tau1.T
    g_vv = tot['g_vv'] + tau1.T @ w
    f = 2.0 * float(np.sum(x * tau1)) + float(tot['f2'][0])
    GL = running
    Goo = np.einsum('ia,jaP->jiP', w, X3, optimize=True)
    return f, (0.5 * (g_oo + g_oo.T), 0.5 * (g_vv + g_vv.T), GL, Goo, X, -w)


def _tile(op, k0, k1, L, UV, BtT, omega, scale, X):
    """(term reaching every GL row, the tile's Fock blocks and f2 share) of
    the occupied rows k0..k1-1; its X rows are written into X."""
    f_, no, nv = op.f, op.no, op.nv
    kt = k1 - k0
    r0, r1 = k0 * nv, k1 * nv
    I = op.ints(k0, k1)                                     # (kt, nv, no, nv)
    D = doubles_denominator(f_.eo, f_.ev, f_.eo[k0:k1])
    T = I / D
    del I
    tau = 2.0 * T - T.transpose(PAIR)
    tau2 = tau.reshape(kt * nv, -1)
    X[r0:r1] = tau2 @ L
    Z, _ = _rd.tile_doubles(op, BtT, k0, k1, omega, scale, 1.0)
    Ut = 4.0 * Z - 2.0 * Z.transpose(PAIR)
    del Z
    f2 = float(np.sum(T * Ut))
    # R rows and the swap partner's rows, so lam is the symmetric adjoint
    R = (UV[r0:r1] @ L.T).reshape(kt, nv, no, nv)
    Rs = (L[r0:r1] @ UV.T).reshape(kt, nv, no, nv)          # R_kcld for l in the tile, as (l d k c)
    G = (2.0 * R - R.transpose(PAIR) + 2.0 * Rs - Rs.transpose(PAIR)) * 0.5 + Ut
    del R, Rs, Ut
    lam = G / D
    del G
    o, v = tile_amplitude_fock(lam, T)
    lam2 = lam.reshape(kt * nv, -1)
    term = np.zeros((no * nv, L.shape[1]))
    term[r0:r1] = lam2 @ L
    term += lam2.T @ L[r0:r1]
    # tau's GL term: sum_ib tau_ibjc UV_ib, rows of the tile on the left
    term += tau2.T @ UV[r0:r1]
    return term, {'g_oo': o, 'g_vv': v, 'f2': np.array([f2])}
