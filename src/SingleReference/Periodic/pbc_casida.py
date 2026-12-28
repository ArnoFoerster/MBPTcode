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

- build_bse_matrices: the full BSE on the same pairs, with sqrt((f_m - f_n)/2)
  on either side of the exchange and of the screened direct term.

`kconserv` is passed in directly
(dfints.kconserv_pair[q] in production), so this code is agnostic to the
q-labeling convention -- Lblock resolves the k-pairs.
"""
import copy
from functools import partial

import numpy as np
from pyscf.pbc.lib.kpts_helper import conj_mapping
from pyscf.pbc.tools import madelung
from src.SingleReference.LinearResponse.casida import CasidaSolver
from src.Base.numerical_flags import flag
from src.Base.numerics.constants import PBC_OCCUPATION_THRESHOLD
from src.SingleReference.Periodic.pbc_head_limit import PeriodicHeadMissing
from src.SingleReference.Periodic.pbc_integrals import zero_transfer
from src.SingleReference.Periodic.pbc_occupations import (
    check_occupation_monotonic, fermi_width, has_fermi_surface,
    is_integer_occupation, levels_of, pair_blocks, stacked_fermi_surface, stacked_Lw,
    static_screening_change, transition_layout, transition_pairs)


class FermiSurfaceTermMissing(RuntimeWarning):
    """The response of pairs of equally filled levels at zero frequency is left out."""


def warn_of_missing_head(name, cell, kpts, coulG_fn, text):
    """Raises the flag `name` with `text` for a three-dimensional cell whose Coulomb
    kernel has no term at q + G = 0, as pyscf's: coulG_fn None, or one that is zero
    there. A finite value stands for the mean over the cell around q = 0. For a slab with
    the kernel of `pbc_slab_limit.make_coulG_slab`, which holds the term of the bare interaction,
    the text is that of `SLAB_WITHOUT_HEAD`."""
    if cell is None:
        return
    xi = getattr(coulG_fn, 'slab_constant', None)
    if cell.dimension == 2 and xi is not None:
        flag(name, f'{SLAB_WITHOUT_HEAD[name]} xi = {xi:.4g} Ha on this k-mesh; on a fine one the error falls as one over the '
                   'number of k-points.', PeriodicHeadMissing, stacklevel=3)
        return
    if cell.dimension != 3:
        return
    if coulG_fn is not None and np.any(coulG_fn(cell, np.zeros(3), np.zeros((1, 3)))):
        return
    flag(name, f'{text} xi = {madelung(cell, kpts):.4g} Ha is the Madelung constant of the k-mesh and eps the dielectric '
               'constant; the error falls as one over the cube root of the number of k-points.',
         PeriodicHeadMissing, stacklevel=3)


BSE_WITHOUT_HEAD = (
    "Bethe-Salpeter equation without the q -> 0 term of the screened interaction: every excitation is too high by xi/eps "
    "if the levels are those of Kohn-Sham or hold the Madelung constant of exxdiv='ewald', and too low by xi (1 - 1/eps) if "
    "they are Hartree-Fock levels without it. G0W0 levels made with exxdiv=None have about the opposite error, and most of it "
    "cancels. Neither error is left with the head in both, in G0W0 (head=True) and here (head=True of KPointBSE, "
    "pbc_head.with_static_head).")


#: for a slab: the kernel holds xi, the diverging part of the bare interaction, and nothing screens it
SLAB_WITHOUT_HEAD = {
    'pbc_gw_no_head':
        "G0W0 of a slab without the screening of the diverging part of the Coulomb interaction. The exchange holds that part, "
        "xi, and the correlation does not screen it: occupied levels are too low, empty ones too high, and the gap is too large "
        "by up to xi. For a slab with a gap head=True of pbc_isdf_gw.qp_energy_thc adds the screening, for a metal slab head=True of "
        "pbc_quasiparticle_mu.quasiparticle_levels; the spectral route has no such term. The levels of a metal slab are not usable without it: "
        "the self-energy of each has a pole at its own energy.",
    'pbc_bse_no_head':
        "Bethe-Salpeter equation of a slab without the screening of the diverging part of the Coulomb interaction. W holds that "
        "part, xi, unscreened: every excitation is too low by up to xi if the levels have it screened, as those of G0W0 with "
        "head=True. G0W0 levels made without it have about the opposite error, and most of it cancels. head=True of KPointBSE "
        "adds the screening, for a metal slab as well, and pbc_head.with_static_head for solve_bse_all_q where the slab has a gap."}


def slab_or_own_kernel(dfints):
    """The Coulomb kernel that the integrals say they hold; beside a reaction field that of the slab alone."""
    return getattr(dfints, 'slab_kernel', None) or getattr(dfints, 'coulG_fn', None)


def pair_energies(dfints, kconserv, mo_energy):
    """e_n - e_m of the pairs of `transition_layout`."""
    pairs = transition_layout(dfints, kconserv, mo_energy)[0]
    return np.concatenate([gap for _, _, _, gap in pairs])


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

    At omega = 0 on the imaginary axis the pairs of equally filled levels are added,
    -(1/nk) sum_t (-df/de) L_t L_t^* over all of them (`fermi_surface_pairs`), for
    occupations that are a Fermi function: the static Fermi-surface term of a metal, as the
    grand potential has it. The screened interaction takes `static_screening_change`.
    """
    mo_energy, mo_occ = levels_of(dfints, mo_energy, mo_occ)
    M, pairs, offsets, N, weight, gap = stacked_Lw(
        dfints, kconserv, mo_energy, mo_occ, threshold)
    if imaginary and omega == 0:
        S = stacked_fermi_surface(dfints, kconserv, mo_energy, mo_occ, fermi_width(mo_energy, mo_occ, dfints.mf),
                                  partial(transition_pairs, mo_energy, mo_occ, threshold=threshold))
        if S is not None:
            pairs_only = -(2.0 / dfints.nkpts) * (M / gap[None]) @ M.conj().T
            return pairs_only - S @ S.conj().T / dfints.nkpts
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


def _casida_blocks(gap, V):
    """A = diag(gap) + V and B = V."""
    return np.diag(gap).astype(np.complex128) + V, V


def solve_pairs(A, B, tda=False):
    """(Omega, X, Y) of `CasidaSolver` for the blocks of one transfer. Where no two
    levels joined by the transfer are filled differently there is no pair, and so
    no state: the transfer screens nothing and adds nothing to a self-energy."""
    if len(A) == 0:
        none = np.zeros((0, 0), dtype=np.complex128)
        return np.zeros(0), none, none
    return CasidaSolver(A, B).solve(tda=tda)


def build_rpa_matrices(dfints, kconserv, mo_energy=None, mo_occ=None,
                       threshold=PBC_OCCUPATION_THRESHOLD,
                       check_monotonic=True):
    """Kresse RPA Casida blocks A(q), B(q), both complex Hermitian.

        A = diag(gap_t) + (1/nk) Mtilde^H Mtilde ,   B = (1/nk) Mtilde^H Mtilde

    with Mtilde carrying sqrt(f_m - f_n). A - B = diag(e_n - e_m) stays
    diagonal and, by the monotonicity `check_occupation_monotonic` checks,
    positive -- so the CasidaSolver squaring trick applies (Kresse Sec. II.D).
    Feed straight to `solve_pairs`.
    """
    mo_energy, mo_occ = levels_of(dfints, mo_energy, mo_occ)
    if check_monotonic:
        check_occupation_monotonic(mo_energy, mo_occ)
    M, pairs, offsets, N, weight, gap = stacked_Lw(
        dfints, kconserv, mo_energy, mo_occ, threshold)
    return _casida_blocks(gap, M.conj().T @ M / dfints.nkpts)


def solve_rpa_spectral(dfints, kconserv, mo_energy=None, mo_occ=None,
                       threshold=PBC_OCCUPATION_THRESHOLD):
    """RPA eigenpairs at momentum transfer q, projected to the aux basis.

    Returns (Omega, rho) with rho[P, S] = sum_t Mtilde[P, t] (X + Y)_S[t], the
    periodic analogue of LinearResponse.solve_rpa_spectral_df's XplusY_proj.
    Mtilde carries sqrt(f_m - f_n), so `build_W_aux_spectral` takes the
    constant 2/nk.
    """
    M, pairs, offsets, N, weight, gap = stacked_Lw(
        dfints, kconserv, mo_energy, mo_occ, threshold)
    A, B = build_rpa_matrices(dfints, kconserv, mo_energy, mo_occ,
                              threshold=threshold)
    Omega, X, Y = solve_pairs(A, B)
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

def with_fermi_surface(dfints, kconserv, W, mo_energy, mo_occ, width, transitions):
    """The static W of a transfer with the response of its pairs of equally filled
    levels, (W^-1 - dPi)^-1, dPi of `static_screening_change`; W itself for occupations of 2 and 0 or without a temperature.
    transitions(k1, k2) lists the pairs that W has already.
    Levels and occupations are those of `levels_of`, which the caller asks."""
    if not width > 0.0:
        return W
    change = static_screening_change(dfints, kconserv, mo_energy, mo_occ, width, transitions)
    out = np.linalg.solve(np.eye(len(W)) - W @ change, W)
    return 0.5 * (out + out.conj().T)


def build_static_W_all_Q(dfints, mo_energy=None, mo_occ=None):
    """Static screened interaction W^Q in the aux basis for every momentum
    transfer Q, as a list indexed by Q (= dfints.kconserv_pair row index).

    W^Q[P,P'] is what screens the BSE direct term at internal transfer Q =
    k - k'. W^Q = (1 - Pi0^Q)^-1 with the static Pi0 of `build_chi0_aux`, in a metal with the
    fillings of `pbc_occupations.screening_occupation`, Hermitian
    in the aux basis at momentum Q, shared with every L-block of a k-pair at that
    transfer. The RPA eigenpairs give the same through `build_W_aux_spectral`, except
    in a metal with a narrow smearing: a pair of levels closer than about 1e-6 Ha is
    below what `CasidaSolver` resolves, and has its full static response here.

    Pairs of equally filled levels are no transitions, but at omega = 0 they
    respond with -df/de: the static Fermi-surface term of a metal, added where
    the occupations are a Fermi function (`static_screening_change`). Other
    occupations have no temperature, and `FermiSurfaceTermMissing` warns.
    """
    mo_energy, mo_occ = levels_of(dfints, mo_energy, mo_occ)
    check_occupation_monotonic(mo_energy, mo_occ)
    width = fermi_width(mo_energy, mo_occ, dfints.mf)
    if np.isnan(width) and has_fermi_surface(mo_occ):
        flag('pbc_fermi_surface_term_missing',
             'static screened interaction with partly filled levels that are no Fermi function of the levels: the static '
             'Fermi-surface term is left out, the response -df/de of pairs of equally filled levels at zero frequency. The '
             'screening is too weak, and Bethe-Salpeter energies are not reliable without it. Use Fermi smearing.',
             FermiSurfaceTermMissing)
    W_all = []
    for Q in range(dfints.nkpts):
        kconserv = dfints.kconserv_pair[Q]
        if width > 0.0:
            M, _, _, _, _, gap = stacked_Lw(dfints, kconserv, mo_energy, mo_occ)
            Pi0 = static_screening_change(dfints, kconserv, mo_energy, mo_occ, width, partial(transition_pairs, mo_energy, mo_occ))
            Pi0 -= (2.0 / dfints.nkpts) * (M / gap) @ M.conj().T
        else:
            Pi0 = build_chi0_aux(dfints, kconserv, 0.0, mo_energy=mo_energy, mo_occ=mo_occ)
        W = np.linalg.inv(np.eye(len(Pi0)) - Pi0)
        W_all.append(0.5 * (W + W.conj().T))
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


def _weighted_pairs(rectangle, K, J):
    """s_K R[K, J] s_J for the pairs of the `PairBlock`s K and J, from the integrals
    R[i, a, j, b] over their rectangles."""
    flat = rectangle.reshape(K.shape[0] * K.shape[1], -1)
    return K.scale[:, None] * flat[np.ix_(K.index, J.index)] * J.scale


def screened_direct_blocks(dfints, q, W_all, mo_occ=None):
    """Yield (ki, kj, A_scr, B_scr), the screened direct integrals of `build_bse_matrices` at
    transfer q between the pairs K = (i @ ki, a @ ki+q) and J = (j @ kj, b @ kj+q) of
    `transition_layout`, with s_K s_J, s = sqrt((f_i - f_a)/2), and without the factor 1/nk.
    k-points without pairs are left out.

    B takes the levels of J at -kj and -(kj+q), where they are filled as at kj and kj+q."""
    kconserv = dfints.kconserv_pair[q]
    cmap = conj_mapping(dfints.cell, dfints.kpts)     # index of -k
    blocks = pair_blocks(transition_layout(dfints, kconserv, mo_occ=mo_occ)[0])
    filled = [k for k, block in enumerate(blocks) if block is not None]
    for ki in filled:
        ka, K = kconserv[ki], blocks[ki]
        for kj in filled:
            kb, J = kconserv[kj], blocks[kj]
            # A: (a b|W|j i), aux momentum kb-ka = kj-ki, -> [i,a,j,b]
            Wd = screened_block(dfints, W_all, ka, kb, kj, ki, K.electrons, J.electrons,
                                J.holes, K.holes).transpose(3, 0, 2, 1)
            # B (Fig 2d): antiresonant J at time-reversed momenta, (a j~|W|b~ i) -> [i,a,j,b]
            kbb, kjb = cmap[kb], cmap[kj]
            Ws = screened_block(dfints, W_all, ka, kjb, kbb, ki, K.electrons, J.holes,
                                J.electrons, K.holes).transpose(3, 0, 1, 2)
            yield ki, kj, _weighted_pairs(Wd, K, J), _weighted_pairs(Ws, K, J)


def exchange_factors(dfints, q, mo_energy=None, mo_occ=None):
    """`stacked_Lw` for the electron-hole exchange 2v of the BSE at total momentum q. That is
    one transfer and no sum over the k-mesh. The factors of a slab at zero transfer are made
    for such sums, so there the exchange reads `dfints.zero_exchange`, with the limit of the
    kernel (`pbc_slab_limit`); integrals without it have one set for both."""
    own = getattr(dfints, 'zero_exchange', None)
    if own is not None and q == zero_transfer(dfints):
        dfints = copy.copy(dfints)
        dfints.L = [own if p == q else L for p, L in enumerate(dfints.L)]
    return stacked_Lw(dfints, dfints.kconserv_pair[q], mo_energy, mo_occ, weight_unit=2.0)


def build_bse_matrices(dfints, q, W_all, mo_energy=None, mo_occ=None):
    """Full (non-TDA) BSE Casida blocks A(q), B(q) at momentum transfer q, in
    the Kresse time-reversal-adapted basis (both complex Hermitian).

    Singlet BSE kernel (2 v - W), the k-point generalization of
    LinearResponse._build_block_df's lBSE branch:

        A[K,J] = delta (e_a,ka - e_i,ki)
                 + (2/nk) s_K (a_ka i_ki | j_kj b_kb) s_J      [e-h exchange, v^q]
                 - (1/nk) s_K (a_ka b_kb | W | j_kj i_ki) s_J  [screened direct, Fig 2(c)]
        B[K,J] = (2/nk) s_K (a_ka i_ki | j_kj b_kb) s_J
                 - (1/nk) s_K (a_ka j~ | W | b~ i_ki) s_J      [screened, Fig 2(d)]

    with K=(i,a,ki), J=(j,b,kj), ka=kconserv[ki], kb=kconserv[kj] over the pairs
    with f_i > f_a and s_K = sqrt((f_i - f_a)/2), which is 1 on a gap. W is
    static, so both kernels act on the change of the density matrix, whose
    elements carry f_i - f_a. A level that is partly filled is i in some pairs
    and a in others; pairs of equally filled levels do not respond. A - B is not
    diagonal, and the occupations do not guarantee that it is positive; where it
    is not, `CasidaSolver` raises `CasidaInstability`. The exchange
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

    W_all: static W^Q for all Q from build_static_W_all_Q. mo_occ: the
    occupations that belong to mo_energy; partly filled ones have to fall with
    the energy (`check_occupation_monotonic`).
    """
    mo_energy, mo_occ = levels_of(dfints, mo_energy, mo_occ)
    if not is_integer_occupation(mo_occ):
        check_occupation_monotonic(mo_energy, mo_occ)
    w = 1.0 / dfints.nkpts

    # e-h exchange v^q = s_K (a_ka i_ki | j_kj b_kb) s_J = M^H M
    M, pairs, offsets, N, weight, gap = exchange_factors(dfints, q, mo_energy, mo_occ)
    A, B = _casida_blocks(gap, 2.0 * w * (M.conj().T @ M))

    for ki, kj, A_scr, B_scr in screened_direct_blocks(dfints, q, W_all, mo_occ):
        block = slice(offsets[ki], offsets[ki + 1]), slice(offsets[kj], offsets[kj + 1])
        A[block] -= w * A_scr
        B[block] -= w * B_scr
    return A, B
