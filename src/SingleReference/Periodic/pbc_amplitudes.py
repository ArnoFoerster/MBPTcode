"""Periodic transition amplitudes chi_a / chi_b -- the k-point generalization of
LinearResponse.transition_amplitudes.AmplitudeGenerator, built on the BSE (or RPA)
eigenpairs from pbc_casida.

chi_a: the GW transition amplitude. Molecular form
    chi_a^S_{p,r} = sum_ia (X+Y)^S_{ia} (ia|pr) = sum_P rho^S_P L_{p,r},
    rho^S_P = sum_ia L_ov[P,ia] (X+Y)^S_{ia}.
Periodic: the exciton S carries momentum transfer q, so the amplitude connects
p @ kp to m @ km = kp - q,
    chi_a^{S,q}_{p kp, m km} = sum_P rho^{S,q}_P L^{kp,km}_{p,m},
with rho^{S,q} the aux-basis projection of the transfer-q eigenvectors
(pbc_casida.solve_rpa_spectral's rho, which carries sqrt(f_m - f_n), or
project_XpY here for BSE vectors, which carries sqrt((f_m - f_n)/2)).
The (transfer-q) rho contracts directly with the (transfer -q) L^{kp,km} block
via the same aux-index contraction as PBCDFIntegrals.reconstruct_eri.
"""
import numpy as np
from pyscf.pbc.lib.kpts_helper import conj_mapping
from src.SingleReference.Periodic.pbc_casida import screened_block
from src.SingleReference.Periodic.pbc_occupations import (
    pair_blocks, stacked_Lw, transition_layout)


def project_XpY(dfints, kconserv, X, Y, mo_occ=None):
    """Aux-basis projection rho[P, S] = sum_t s_t L(ki->ka)[P, mn] (X+Y)^S_t over
    the pairs t = (m @ ki, n @ ka) of `transition_layout`, s_t = sqrt((f_m - f_n)/2).

    For the BSE X, Y at transfer q, whose callers have the prefactor 2/nk;
    pbc_casida.solve_rpa_spectral's rho carries sqrt(f_m - f_n) and goes with
    1/nk. kconserv = kconserv_pair[q].
    """
    return stacked_Lw(dfints, kconserv, mo_occ=mo_occ, weight_unit=2.0)[0] @ (X + Y)


def get_chi_a(dfints, q, rho, kp):
    """GW transition amplitude chi_a^{S,q}[p @ kp, m @ km=kp-q] for target k-point kp.

    rho[P, S] : aux-basis projection of the transfer-q eigenvectors (project_XpY
    or solve_rpa_spectral). Returns (nstates, nmo, nmo), the amplitude over all
    orbitals p @ kp (rows) and m @ km (cols).
    """
    km = dfints.kpoint_minus_q(q, kp)
    L = dfints.Lblock(kp, km)                       # (naux, nmo, nmo)
    return np.einsum('PS,Ppm->Spm', rho, L)


def _span(mask):
    """The smallest slice that holds every True of `mask`."""
    at = np.flatnonzero(mask)
    return slice(int(at[0]), int(at[-1]) + 1) if len(at) else slice(0, 0)


def get_chi_b_vertex(dfints, q, W_all, X, Y, kp, mo_occ=None, thermal=False):
    """Vertex-correction transition amplitude chi_b^{S,q}[r @ kr, p @ kp] for
    target k-point kp, with kr = kp - q the internal k-point: (hole, particle),
    the amplitudes of its two poles.

    Periodic form of LinearResponse.transition_amplitudes.get_chi_b_vertex_df (restricted,
    W-dressed). The exciton S of transfer q is the eigenvector v_S of the pair
    space of that transfer, X on the excitations (a @ ki+q, i @ ki) and Y on
    the de-excitations (j @ k+q, b @ k), which the time-reversal-adapted layout
    stores in the slice kj = -(k+q). The amplitude closes the exciton with the
    screened exchange, sum_pairs v (v p|W|r w)^*, over EVERY slice: the W
    transfer kr - k changes from slice to slice. The particle branch has the
    pole at +Omega_S, eigenvector (X, Y), the hole branch the pole at -Omega_S,
    eigenvector (Y, X):

        particle[r,p] = sum_k [ X_k,ia (a p|r i)^* + Y_-(k+q),jb (j p|r b)^* ]
        hole[r,p]     = sum_k [ Y_k,ia (a p|r i)^* + X_-(k+q),jb (j p|r b)^* ]

    with a @ k+q, i @ k, j @ k+q, b @ k, over the pairs of `transition_layout`,
    X and Y times sqrt((f_i - f_a)/2). An r with electrons in it has a hole
    branch, one with room a particle branch, a partly filled one both; the
    branch it has not is zero. With `thermal` every r has both: at a temperature
    the Bose function adds to the weight of either pole, whatever the filling. For
    a gap without a temperature hole + particle is one amplitude, and
    at nk = 1 the molecular one: X (a p|i c) + Y (a c|i p) for a virtual c and
    X (a l|i p) + Y (a p|i l) for an occupied l. Each is (nstates, nmo, nmo):
    internal r @ kr (rows), target p @ kp (cols).
    """
    if mo_occ is None:
        mo_occ = dfints.mo_occ
    nmo = dfints.nmo
    kconserv = dfints.kconserv_pair[q]
    kr = dfints.kpoint_minus_q(q, kp)            # internal k
    cmap = conj_mapping(dfints.cell, dfints.kpts)
    pairs, offsets, _ = transition_layout(dfints, kconserv, mo_occ=mo_occ)
    blocks = pair_blocks(pairs)
    allp = slice(0, nmo)
    filling = np.asarray(mo_occ)[kr]

    hole, particle = np.zeros((2, X.shape[1], nmo, nmo), dtype=np.complex128)
    room, filled = (allp, allp) if thermal else (_span(filling < 2.0), _span(filling > 0.0))
    branches = ((particle, room, X, Y), (hole, filled, Y, X))
    for k in range(dfints.nkpts):
        kq = kconserv[k]                          # k + q
        kt = cmap[kq]                             # slice of the pair (j @ k+q, b @ k)
        sd = slice(offsets[k], offsets[k + 1])
        st = slice(offsets[kt], offsets[kt + 1])
        direct, turned = blocks[k], blocks[kt]
        # (a p|r i)^* and (j p|r b)^*, W at transfer kr - k
        if direct is not None:
            Ia = screened_block(dfints, W_all, kq, kp, kr, k, direct.electrons,
                                allp, allp, direct.holes).conj()
        if turned is not None:
            Ij = screened_block(dfints, W_all, kq, kp, kr, k, turned.holes,
                                allp, allp, turned.electrons).conj()
        for chi, r, first, second in branches:
            term = 0.0
            if direct is not None:
                term = term + np.einsum('apri,iaS->Srp', Ia[:, :, r],
                                        direct.amplitudes(first[sd]))
            if turned is not None:
                term = term + np.einsum('jprb,jbS->Srp', Ij[:, :, r],
                                        turned.amplitudes(second[st]))
            chi[:, r] += term
    return hole, particle
