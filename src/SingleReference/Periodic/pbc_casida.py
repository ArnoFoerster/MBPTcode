"""Periodic RPA polarizability at momentum transfer q -- the k-point
generalization of LinearResponse.linear_response's RPA blocks and
solve_rpa_screening_df, feeding the complex-Hermitian CasidaSolver
(Sander/Maggio/Kresse, PRB 92, 045209).

One transition space serves a gap and a metal: the ordered pairs (m @ ki,
n @ ka = kconserv[ki]) with f_m > f_n of `pbc_occupations.transition_layout`,
each carrying sqrt(f_m - f_n) in the stacked factor Mtilde
(`pbc_occupations.stacked_Lw`). With occupations of 0 or 2 these are the
occupied-virtual pairs with f_m - f_n = 2.

- build_chi0_aux: the non-interacting polarizability Pi0^q in the DF auxiliary
  basis, Pi0 = (2/nkpts) sum_t (f_m - f_n) L_t g L_t^H. On a gap it matches
  pyscf.pbc.gw.krgw_ac.get_rho_response to machine precision -- the trustworthy
  finite-q oracle for the momentum bookkeeping (pyscf's tdscf get_ab is BUGGY
  at finite kshift and disagrees with its own gen_vind, so it is NOT used).

- build_rpa_matrices: the Kresse time-reversal-adapted Casida blocks A(q),B(q)
  for the RPA bubble. Per Kresse Eqs. 32-33/56-58, in that basis A and B are
  both Hermitian and the coupling is the SAME Hermitian matrix in A and B (only
  A carries the extra diagonal A - B = energy differences):

      A = diag(e_n - e_m) + (1/nkpts) Mtilde^H Mtilde,   B = (1/nkpts) Mtilde^H Mtilde,

  which on a gap is A = D + (2/nkpts) V_dir with V_dir[(ki,ia),(kj,jb)] =
  (a_ka i_ki | j_kj b_kb), and the molecular A = D + 2 V_iajb at nkpts=1.

The full BSE below keeps the integer occupied-virtual rectangle (`ov_layout`,
`stacked_Lov`): its screened direct term is built per (occupied, virtual) block
and is defined for a gap only. `kconserv` is passed in directly
(dfints.kconserv_pair[q] in production), so this code is agnostic to the
q-labeling convention -- Lblock resolves the k-pairs.
"""
import numpy as np
from pyscf.pbc.lib.kpts_helper import conj_mapping
from src.SingleReference.LinearResponse.casida import CasidaSolver
from src.Base.numerics.constants import PBC_OCCUPATION_THRESHOLD
from src.SingleReference.Periodic.pbc_occupations import (
    check_occupation_monotonic, stacked_Lw)


def ov_layout(dfints, kconserv):
    """(offsets, N, nocc, nvirt) for the (ki,i,a) flattened occupied-virtual
    transition space of the BSE."""
    nk = dfints.nkpts
    nocc = dfints.nocc
    nvirt = dfints.nmo - nocc
    sizes = [int(nocc[ki] * nvirt[ki]) for ki in range(nk)]
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    return offsets, int(offsets[-1]), nocc, nvirt


def stacked_Lov(dfints, kconserv):
    """M[L, (ki,i,a)]: occ-virt DF factor stacked over ki, and the flat layout.

    M is the bra-conjugated occ-virt block so that V_dir = M^H M reproduces the
    direct Coulomb (a_ka i_ki | j_kj b_kb).
    """
    offsets, N, nocc, nvirt = ov_layout(dfints, kconserv)
    # naux from the blocks actually used at THIS transfer, not from L[0]: naux
    # can differ between momentum transfers in GDF, so L[0] need not carry the
    # right auxiliary momentum.
    naux = dfints.Lblock(0, kconserv[0]).shape[0]
    M = np.zeros((naux, N), dtype=np.complex128)
    for ki in range(dfints.nkpts):
        ka = kconserv[ki]
        Lov = dfints.Lblock(ki, ka)[:, :nocc[ki], nocc[ka]:]     # (naux, no, nv)
        M[:, offsets[ki]:offsets[ki + 1]] = Lov.reshape(naux, -1)
    return M, offsets, N, nocc, nvirt


def _diag_energies(dfints, kconserv, mo_energy):
    offsets, N, nocc, nvirt = ov_layout(dfints, kconserv)
    d = np.zeros(N)
    for ki in range(dfints.nkpts):
        ka = kconserv[ki]
        dia = (mo_energy[ka, nocc[ka]:][None, :] - mo_energy[ki, :nocc[ki]][:, None])
        d[offsets[ki]:offsets[ki + 1]] = dia.ravel()
    return d


def build_chi0_aux(dfints, kconserv, omega, mo_energy=None, mo_occ=None,
                   imaginary=True, eta=0.0,
                   threshold=PBC_OCCUPATION_THRESHOLD):
    """Non-interacting polarizability Pi0^q(omega) in the auxiliary basis.

        Pi0 = (2/nk) sum_t (f_m - f_n) * g(omega, -gap_t) * L_t L_t^*

    summed over ORDERED pairs with f_m > f_n, which is half the pairs; the
    reversed pair contributes identically, hence the 2. On a gap f_m - f_n = 2
    and this is (4/nk) sum over occ-virt, pyscf's krgw_ac.get_rho_response.

    g is d/(omega^2 + d^2) on the imaginary axis with d = e_m - e_n = -gap
    (negative), or the real-axis 1/(omega - d + i eta) - 1/(omega + d + i eta).
    Hermitian (imaginary axis) / complex (real axis).
    """
    M, pairs, offsets, N, weight, gap = stacked_Lw(
        dfints, kconserv, mo_energy, mo_occ, threshold, sqrt_weight=True)
    if N == 0:
        naux = dfints.Lblock(0, kconserv[0]).shape[0]
        return np.zeros((naux, naux), dtype=np.complex128)
    d = -gap                                     # e_m - e_n < 0
    if imaginary:
        g = d / (omega ** 2 + d * d)
    else:
        g = 1.0 / (omega - d + 1j * eta) - 1.0 / (omega + d + 1j * eta)
    # sqrt(w) sits in M on both sides, so M diag(g) M^H already carries w.
    return (2.0 / dfints.nkpts) * (M * g[None]) @ M.conj().T


def build_rpa_matrices(dfints, kconserv, mo_energy=None, mo_occ=None,
                       threshold=PBC_OCCUPATION_THRESHOLD,
                       check_monotonic=True):
    """Kresse RPA Casida blocks A(q), B(q), both complex Hermitian.

        A = diag(gap_t) + (1/nk) Mtilde^H Mtilde ,   B = (1/nk) Mtilde^H Mtilde

    with Mtilde carrying sqrt(f_m - f_n). A - B = diag(e_n - e_m) stays
    diagonal and, by the monotonicity `check_occupation_monotonic` checks,
    positive -- so the CasidaSolver squaring trick applies (Kresse Sec. II.D).
    Feed straight to CasidaSolver(A, B).solve().
    """
    if mo_energy is None:
        mo_energy = dfints.mo_energy
    if mo_occ is None:
        mo_occ = dfints.mo_occ
    if check_monotonic:
        check_occupation_monotonic(mo_energy, mo_occ)
    M, pairs, offsets, N, weight, gap = stacked_Lw(
        dfints, kconserv, mo_energy, mo_occ, threshold, sqrt_weight=True)
    V = M.conj().T @ M
    A = np.diag(gap).astype(np.complex128) + V / dfints.nkpts
    B = V / dfints.nkpts
    return A, B


def solve_rpa_spectral(dfints, kconserv, mo_energy=None, mo_occ=None,
                       threshold=PBC_OCCUPATION_THRESHOLD):
    """RPA eigenpairs at momentum transfer q, projected to the aux basis.

    Returns (Omega, rho) with rho[P, S] = sum_t Mtilde[P, t] (X + Y)_S[t], the
    periodic analogue of LinearResponse.solve_rpa_spectral_df's XplusY_proj.
    Mtilde carries sqrt(f_m - f_n), so `build_W_aux_spectral` takes the
    constant 2/nk.
    """
    M, pairs, offsets, N, weight, gap = stacked_Lw(
        dfints, kconserv, mo_energy, mo_occ, threshold, sqrt_weight=True)
    A, B = build_rpa_matrices(dfints, kconserv, mo_energy, mo_occ,
                              threshold=threshold)
    Omega, X, Y = CasidaSolver(A, B).solve()
    return Omega, M @ (X + Y)


def build_W_aux_spectral(dfints, Omega, rho, omega=0.0, imaginary=True, eta=0.0):
    """Screened interaction W^q(omega) in the aux basis from RPA eigenpairs.

    Spectral form (cross-checked against the (1-Pi0)^{-1} inversion to 1e-15 at
    all frequencies; the -2/nkpts constant is fixed by that match, with
    sqrt(f_m - f_n) folded into rho by `solve_rpa_spectral`):

        W(i nu) = I - (2/nkpts) sum_S rho_S rho_S^H * Omega_S / (nu^2 + Omega_S^2)

    On the real axis (imaginary=False), the retarded continuation
    (i nu -> omega) of Omega/(nu^2+Omega^2) = 1/2 [1/(Omega-omega) +
    1/(Omega+omega)]:

        W(omega) = I - (2/nkpts) sum_S rho_S rho_S^H * 1/2
                       [1/(Omega_S - omega - i eta) + 1/(Omega_S + omega + i eta)]

    Both forms coincide at omega = nu = 0, the static limit.
    """
    naux = rho.shape[0]
    c = 2.0 / dfints.nkpts
    if imaginary:
        denom = Omega / (omega ** 2 + Omega ** 2)
    else:
        denom = 0.5 * (1.0 / (Omega - omega - 1j * eta)
                       + 1.0 / (Omega + omega + 1j * eta))
    return np.eye(naux, dtype=np.complex128) - c * (rho * denom[None]) @ rho.conj().T


# ---------------------------------------------------------------------------
# Full BSE per momentum transfer q
# ---------------------------------------------------------------------------
#
# Integer occupations only (the occupied-virtual rectangle). No driver calls it
# yet: `pbc_self_energy`'s vertex self-energy and the tests are its users.

def build_static_W_all_Q(dfints, mo_energy=None):
    """Static screened interaction W^Q in the aux basis for every momentum
    transfer Q, as a list indexed by Q (= dfints.kconserv_pair row index).

    W^Q[P,P'] is what screens the BSE direct term at internal transfer Q =
    k - k'. Built from the Kresse RPA eigenpairs at omega=0 (imaginary axis
    static limit), so W^Q is Hermitian in the aux basis at momentum Q, shared
    with every L-block of a k-pair at that transfer.
    """
    if mo_energy is None:
        mo_energy = dfints.mo_energy
    mo_energy = np.asarray(mo_energy)
    W_all = []
    for Q in range(dfints.nkpts):
        Omega, rho = solve_rpa_spectral(dfints, dfints.kconserv_pair[Q], mo_energy=mo_energy)
        W_all.append(build_W_aux_spectral(dfints, Omega, rho, omega=0.0, imaginary=True))
    return W_all


def screened_block(dfints, W_all, k1, k2, k3, k4, s1, s2, s3, s4):
    """Screened 4-index MO block sum_{PP'} L^{k1,k2}_{P,pq} W^Q_{PP'}
    L^{k3,k4}_{P',rs} for orbital ranges s1..s4, with Q the momentum transfer
    of the (k1,k2) pair and W^Q = conj(W_all[Q]): W_all is built from
    Pi = M M^H with M the bra-conjugated L_ov, the transpose of the orientation
    a left factor of transfer Q contracts with. Reduces to the bare DF block
    (PBCDFIntegrals.reconstruct_eri) when W^Q = I.

    Requires k1-k2+k3-k4 = 0 so the two L-blocks share aux momentum Q = k2-k1.
    """
    Q = dfints.pair_to_q(k1, k2)
    L12 = dfints.Lblock(k1, k2)[:, s1, s2]
    L34 = dfints.Lblock(k3, k4)[:, s3, s4]
    # pairwise, W with the smaller L-block first: the one intermediate has that block's size
    return np.einsum('Ppq,PR,Rrs->pqrs', L12, W_all[Q].conj(), L34, optimize=True)


def build_bse_matrices(dfints, q, W_all, mo_energy=None):
    """Full (non-TDA) BSE Casida blocks A(q), B(q) at momentum transfer q, in
    the Kresse time-reversal-adapted basis (both complex Hermitian).

    Singlet BSE kernel (2 v - W), the k-point generalization of
    LinearResponse._build_block_df's lBSE branch:

        A[K,J] = delta (e_a,ka - e_i,ki)
                 + (2/nk) (a_ka i_ki | j_kj b_kb)          [e-h exchange, v^q]
                 - (1/nk) (a_ka b_kb | W | j_kj i_ki)       [screened direct, Fig 2(c)]
        B[K,J] = (2/nk) (a_ka i_ki | j_kj b_kb)
                 - (1/nk) (a_ka j~ | W | b~ i_ki)           [screened, Fig 2(d)]

    with K=(i,a,ki), J=(j,b,kj), ka=kconserv[ki], kb=kconserv[kj]. The exchange
    (Hartree) carries the BSE transfer q and is the SAME Hermitian block in A
    and B (Kresse Eq. 57). The screened direct term of A carries internal
    transfer kj-ki. For B, the antiresonant partner J sits at time-reversed
    momenta (Kresse Eq. 58: the Y/antiresonant component lives at -k-q), so its
    virtual b and occupied j are pulled from the conjugate k-points
    b~ = conj(kb), j~ = conj(kj); this is what makes B momentum-conserving AND
    Hermitian at finite q (b and j taken at kb, kj carry 2q and give neither).
    Both screened terms carry 1/nk (bare part 1/nk, correlation 1/nk^2 via W's
    own 1/nk), reducing to the molecular factors at nk=1. The order of the
    indices inside each integral is fixed by momentum conservation; the
    orders (i j|W|a b) and (i b~|W|j~ a) carry 2(ki - kj) and are right only on
    a mesh where every q equals -q, so the folding check needs a 3-point mesh
    (tests/test_pbc_bse.py).

    W_all: static W^Q for all Q from build_static_W_all_Q.
    """
    if mo_energy is None:
        mo_energy = dfints.mo_energy
    mo_energy = np.asarray(mo_energy)
    nk = dfints.nkpts
    kconserv = dfints.kconserv_pair[q]
    cmap = conj_mapping(dfints.cell, dfints.kpts)     # kbar = index of -k
    w = 1.0 / nk

    # e-h exchange v^q = (a_ka i_ki | j_kj b_kb) = M^H M, in (ki,i,a) layout
    M, offsets, N, nocc, nvirt = stacked_Lov(dfints, kconserv)
    V_dir = M.conj().T @ M
    d_all = _diag_energies(dfints, kconserv, mo_energy)

    A = np.diag(d_all).astype(np.complex128) + 2.0 * w * V_dir
    B = 2.0 * w * V_dir.copy()

    def occ(k):
        return slice(0, nocc[k])

    def vir(k):
        return slice(nocc[k], dfints.nmo)

    for ki in range(nk):
        ka = kconserv[ki]
        sl_i = slice(offsets[ki], offsets[ki + 1])
        for kj in range(nk):
            kb = kconserv[kj]
            sl_j = slice(offsets[kj], offsets[kj + 1])

            # A screened direct: (a b|W|j i), aux momentum kb-ka = kj-ki, -> [i,a,j,b]
            Wd = screened_block(dfints, W_all, ka, kb, kj, ki,
                                 vir(ka), vir(kb), occ(kj), occ(ki))
            A_scr = Wd.transpose(3, 0, 2, 1)
            A[sl_i, sl_j] -= w * A_scr.reshape(A_scr.shape[0] * A_scr.shape[1], -1)

            # B screened (Fig 2d): antiresonant J at time-reversed momenta,
            # (a j~|W|b~ i) with b~=conj(kb), j~=conj(kj), -> [i,a,j,b]
            kbb, kjb = cmap[kb], cmap[kj]
            Ws = screened_block(dfints, W_all, ka, kjb, kbb, ki,
                                 vir(ka), occ(kjb), vir(kbb), occ(ki))
            B_scr = Ws.transpose(3, 0, 1, 2)
            B[sl_i, sl_j] -= w * B_scr.reshape(B_scr.shape[0] * B_scr.shape[1], -1)

    return A, B
