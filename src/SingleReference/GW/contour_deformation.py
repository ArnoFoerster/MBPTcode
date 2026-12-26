"""Quasiparticle energies by contour deformation: no analytic continuation.

Rotating the omega' contour in Sigma_c = (i/2pi) int G(omega+omega') W_c(omega')
onto the imaginary axis, and collecting the poles of G swept over:

    Sigma^c_pp(omega) = Sigma^int + Sigma^res

    Sigma^int = -(1/pi) int_0^inf dnu sum_q  (omega - eps_q)
                       / [(omega - eps_q)^2 + nu^2]  W^c_pq,qp(i.nu)

    Sigma^res = - sum_{i occ,  eps_i > omega} W^c_pi,ip(eps_i - omega)
                + sum_{a virt, eps_a < omega} W^c_pa,ap(omega - eps_a)

with a half-weight where a pole sits exactly on the contour. The imaginary-axis
term needs the screening only on the quadrature grid, where it is smooth; each
RESIDUE needs W at a REAL frequency |eps_q - omega|, which is where this route
costs and where it can be wrong. The imaginary-axis routes reach the real axis
by Pade-continuing Sigma_c instead, and that map is not differentiable: forward
mode through Thiele's recursion gives a derivative of order 1e11, because it
divides by inverse differences that approach zero.

What the diagonal self-energy of one state needs of the three-index tensor is
its slice Bp = B[:, p, :], (naux, norb): every W^c_pq,qp above is Bp[:,q]^T
[W - I] Bp[:,q]. The full tensor is (naux, norb, norb) -- 90 GB at 150 atoms --
and never enters. The imaginary-axis screening comes in as W(i.nu) Bp (`wbp`)
or, better, already contracted to wc[nu, q] = Bp[:,q]^T [W(i.nu) - I] Bp[:,q]
(`wc`, nfreq x norb): nothing else of it is ever needed, and each later Sigma
evaluation then costs nfreq x norb. Built from proj(tau) by
`cd_screening_contraction_multi` the whole route is O(N^3); built explicitly from
C_ov by `wc_explicit` it is O(naux^2 nocc nvirt) per frequency.

WHAT MAKES IT WRONG. A residue frequency landing on a particle-hole transition
sits on a real pole of chi0, and W and its frequency derivative there are
arbitrarily large.

OMEGA = EPS_Q IS NOT A POLE. Sigma_c has its poles at eps_q -/+ Omega_s, but
the split above has a step at eps_q: the integral term jumps by W^c_pq,qp(0)
and the residue term, gaining or losing q, jumps back by the same amount. The
integral's jump comes from a Lorentzian of half-width |omega - eps_q| at
nu = 0, which a fixed quadrature cannot follow once the width falls below its
smallest node. `cd_integral_weights` integrates that Lorentzian's singular
part exactly, so the total is continuous through every orbital energy.

The residue SET is a discrete choice, and the total is analytic where it
changes -- the integral term compensates the jump -- so a gradient freezes the
set at the reference geometry and differentiates one fixed branch; re-deciding
it per geometry would put a step in the surface. The adjoints themselves live
in `gradients.gwbse.contour_deformation_adjoint`.

`solve_qp_energy_contour` is the driver `calc_qp_energy(mode='space-time',
continuation='cd'|'laplace'|'sop')` enters: one ISDF factorization, one
proj(tau) sweep, one contour grid, and then either this module's
quasiparticle equation, solved by the one bracket-and-refine root finder of
`Solvers.qp_equation`, or the pole model of `sum_over_poles`. 'cd' and
'laplace' solve the SAME equation and differ only in the backend the residues read W from: the
explicit O(N^4) chi0(w') of `real_screening.ExplicitRealScreening`, or the
O(N^3) cosh transform of the proj(tau) the integral term already built. The
cubic one exists only below the particle-hole gap and REFUSES above it rather
than fall back, because a continuation that silently changes route returns a
different functional under the name asked for.

IN A CONTINUUM ALL THREE SCREEN BARE. Duchemin, Guido, Jacquemin and Blase,
Chem. Sci. 9, 4430 (2018) build Sigma_c from the gas-phase W and put the whole
reaction field in the static shift of their Eq. (18); screening Sigma_c with
W[v + vtilde] as well counts that polarization twice. So the integral term,
both residue backends and the pole fit read the bare factor D T, and the shift
comes from the dressed static screening W(0) of the same factors. The factors
handed in stay dressed, which is what the BSE kernel screens with.
"""
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import scipy.linalg

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (BYTES_PER_GB, CD_NFREQ, CD_NTAU, HARTREE_TO_EV,
                                         ISDF_TILE_GB, PAIR_COLUMN_BLOCK,
                                         PAIR_TILE_KERNEL, PAIR_TILE_KERNELS,
                                         PAIR_TILE_MEMBERS, PAIR_TILE_STATES,
                                         QP_ROOT_MAX_ITER,
                                         QP_ROOT_TOL,
                                         RESIDUE_FREQ_MARGIN, RESIDUE_ON_CONTOUR_TOL,
                                         SOP_FIT_STRIDE)
from pyscf import scf as pyscf_scf

from src.Base.environment_seam import environment_of
from src.Base.numerics.numerics import (numerics_or_default,
                                        refuse_surface_self_energy)
from src.Base.pyscf.pyscf_interface import (get_orbital_energies,
                                            require_closed_shell_or_unrestricted,
                                            spin_index)
from src.Base.utils.grids.grids import gap_scaled_w0, gauss_legendre_grid
from src.Base.utils.parallel.mpi_grid import OwnedSlices, allgather_rows
from src.Base.utils.parallel.threads import (blas_single_threaded, budget,
                                             row_map)
from src.Base.utils.grids.time_frequency import TimeFrequencyGrid
from src.Base.orbital_spaces import particle_hole_window
from src.SingleReference.GW.qp_solve import (add_reaction_field, channel_anchor,
                                             static_exchange_diagonal)
from src.SingleReference.GW.reaction_field import (
    separable_gauge_transform, separable_quasiparticle_shift,
    shift_after_solve)
from src.SingleReference.GW.real_screening import (ExplicitRealScreening, LaplaceRealScreening,
                                                   ResidueRefused, residue_set, screening_aux)
from src.Base.orbital_spaces import ov_energies
from src.SingleReference.GW.space_time import separable_factors
from src.SingleReference.GW.sum_over_poles import (compressible,
                                                  degenerate_state_supports,
                                                  qp_energy_sop)
from src.SingleReference.LinearResponse.space_time import (
    ProjRows, frequency_blocks, laplace_representation_error, layout_tile_gb,
    owned_frequency_blocks, shared_with_helpers,
    polarizability_projected_sweep, spin_summed, static_screening_grid,
    static_screening_matrix, static_screening_matrix_unrestricted, three_index_ov, three_index_slice)
from src.Solvers.qp_equation import qp_start, solve_qp_equation_scan


def require_three_index(C_ov, what):
    if C_ov is None:
        raise ResidueRefused(
            f"{what} needs C_ov = B[:, occ, virt] as (naux, nocc*nvirt) and it "
            f"was not supplied. A frontier state sweeps no residues and needs "
            f"none once the imaginary-axis screening comes in as wbp or wc.")


def residue_backend(real_screening, C_ov, eps, nocc, eta):
    """The backend the residue term uses: the one given, else explicit from C_ov."""
    if real_screening is not None:
        return real_screening
    require_three_index(C_ov, 'the residue term')
    return ExplicitRealScreening(C_ov, eps, nocc, eta)


class _PointApplies:
    """A residue backend that keeps the W(freq) b it applied at the last
    point: the root finder evaluates the value and the slope of the
    quasiparticle equation at the same frequency, and the slope's residues
    apply W to the same vectors at the same frequencies as the value's
    (`sigma_cd`, `sigma_cd_slope`). The kept arrays are the ones computed,
    so no bit moves. The latest `size` are kept: a point applies W to at
    most one vector per orbital."""

    def __init__(self, backend, size):
        self.backend, self.size, self.kept = backend, size, OrderedDict()

    def apply(self, freq, b):
        key = (float(freq), b.tobytes())
        y = self.kept.get(key)
        if y is None:
            y = self.kept[key] = self.backend.apply(freq, b)
            if len(self.kept) > self.size:
                self.kept.popitem(last=False)
        return y

    def slope(self, freq, y):
        return self.backend.slope(freq, y)


def cd_integral_weights(de, nu_points, nu_weights):
    """(c, dc), each (nfreq, norb): Sigma^int = -(1/pi) sum_kq c[k,q] wc[k,q],
    and dc = dc/d(de), for de = omega - eps.

    The integrand is g_q = de_q / (de_q^2 + nu^2) times wc_q(nu). The exact
    integral of g_q is (pi/2) sign(de_q) at any width, while a quadrature's
    goes to zero with de_q once |de_q| drops below its smallest node. So the
    singular part is integrated in closed form,

        int g wc = c_q int g h  +  int g [wc - c_q h],

    with h = a^2 / (a^2 + nu^2), int g h = (pi/2) sign(de) a / (a + |de|),
    and c_q = wc_q(0). The remainder vanishes like nu^2 at nu = 0, so the
    quadrature carries it at any width. wc is even in nu, so wc_q(0) is
    extrapolated in nu^2 from the two smallest nodes (coefficients about 1.04
    and -0.04 on Gauss-Legendre), which does not amplify noise in wc. a is
    four times the median node, about twice the gap. Matching the curvature
    as well would read it off two nodes 1e-4 Ha apart and multiply the noise
    of a fitted transform by 1e5.

    In weights: c = W_k g_kq plus, on the two smallest nodes, their
    extrapolation coefficients times the quadrature's error on g h. Away from
    every orbital energy that error is negligible; near one it supplies the
    missing jump. Linear in wc, so every adjoint that pushes W_k g_kq onto
    wc[k] pushes c[k] instead.

    Residual error at |de| near the smallest node, for
    wc = Omega^2/(Omega^2 + nu^2) and Omega >= 0.3 Ha: at most 6e-9 of wc(0)
    on the value and 2e-4 of wc(0) on the slope
    (`tests/test_cd_singular_part.py`).
    """
    de = np.asarray(de, float)
    nu = np.asarray(nu_points, float)
    wt = np.asarray(nu_weights, float)
    den = de[None, :] ** 2 + nu[:, None] ** 2
    g = de[None, :] / den
    dg = (nu[:, None] ** 2 - de[None, :] ** 2) / den ** 2
    c = wt[:, None] * g
    dc = wt[:, None] * dg
    k1, k2 = np.argsort(nu)[:2]
    n1, n2 = nu[k1] ** 2, nu[k2] ** 2
    a = 4.0 * float(np.median(nu))
    h = wt * a * a / (a * a + nu ** 2)
    # inside RESIDUE_ON_CONTOUR_TOL the residue term takes the pole at half
    # weight, so the closed form takes sign 0 there
    side = np.where(np.abs(de) < RESIDUE_ON_CONTOUR_TOL, 0.0, np.sign(de))
    ad = a + np.abs(de)
    err = 0.5 * np.pi * side * a / ad - h @ g
    derr = -0.5 * np.pi * a / ad ** 2 - h @ dg
    for k, coef in ((k1, n2 / (n2 - n1)), (k2, -n1 / (n2 - n1))):
        c[k] += coef * err
        dc[k] += coef * derr
    return c, dc


class ScreeningNotPositive(RuntimeWarning):
    """1 - chi0(i.nu) refused by Cholesky, solved by LU."""


def screening_solver(eps_mat):
    """x -> [1 - chi0(i.nu)]^-1 x, factorized once: Cholesky, else LU.

    On the imaginary axis chi0(i.nu) = D^T chi0_grid(i.nu) D is negative
    semidefinite for any real gauge D, bare or dressed, so 1 - chi0 >= 1 and
    Cholesky (half the flops of LU, one triangle read) applies. A matrix it
    refuses is solved by LU, with a warning.

    The returned solve takes `check_finite` (default True, scipy's own scan
    of the right-hand side and of the factor on every call): a caller that
    solves many blocks against one factor and knows its columns are finite
    passes False. The factorization has scanned the matrix once already, so
    the factor itself is finite.
    """
    try:
        cho = scipy.linalg.cho_factor(eps_mat)
    except np.linalg.LinAlgError:
        flag('screening_not_positive_definite',
             '1 - chi0(i.nu) is not positive definite, which no real '
             'symmetric gauge of the imaginary-axis chi0 allows; solved by LU '
             'instead of Cholesky', ScreeningNotPositive)
        lu = scipy.linalg.lu_factor(eps_mat)
        return lambda b, check_finite=True: scipy.linalg.lu_solve(
            lu, b, check_finite=check_finite)
    return lambda b, check_finite=True: scipy.linalg.cho_solve(
        cho, b, check_finite=check_finite)


def screening_contraction(Bp, wbp):
    """wc[k, q] = sum_P Bp[P,q] [W(i.nu_k) Bp - Bp][P,q] -- NO omega in it.

    The imaginary-axis term's only omega dependence is the scalar
    (omega - eps_q) / [(omega - eps_q)^2 + nu^2], so this is built once and each
    later Sigma evaluation costs nfreq x norb instead of a full sweep over the
    screening.
    """
    return np.einsum('Pq,kPq->kq', Bp, wbp - Bp, optimize=True)


def wc_explicit(Bp, C_ov, d, nu_points):
    """The same contraction from the explicit particle-hole screening: O(N^4)
    per frequency, the reference the cubic route is checked against."""
    return np.stack([np.einsum('Pq,PQ,Qq->q', Bp,
                               screening_aux(C_ov, d, nu, True)[0], Bp,
                               optimize=True) for nu in nu_points])


def cd_screening_contraction_multi(proj_tau, cosft_wt, Bps,
                                   tile_gb=ISDF_TILE_GB, freq_indices=None):
    """wc[nu, q] of the module docstring for a LIST of bra slices, sharing the work.

    The matrix [1 - chi0(i.nu)] depends on the frequency alone, not on which
    state is being screened, so rebuilding chi0 and factorizing it once per
    state is pure waste. Frequency runs OUTSIDE and states inside: one
    tensordot and one Cholesky per frequency serve every state, each of which
    then costs only a triangular solve. For a BSE quasiparticle set of n
    states that is n times fewer factorizations and n times fewer chi0
    rebuilds.

    freq_indices: the frequencies this rank computes; every other row of each
    wc stays zero, so the sum over ranks is the whole. A frequency's result is
    its own row and the factorization is the cost, which makes this the
    reduction-free axis to split (nfreq x norb per state to gather).
    The chi0 rows are the serial block's rows on any BLAS
    (`owned_frequency_blocks`), so the sum over ranks, which adds exact
    zeros, is the serial wc bitwise. Serial (None) is bitwise unchanged.
    """
    return cd_pair_contraction_multi(proj_tau, cosft_wt, Bps,
                                     [(i, i) for i in range(len(Bps))],
                                     tile_gb=tile_gb, freq_indices=freq_indices)


def cd_pair_contraction_multi(proj_tau, cosft_wt, Bps, pairs,
                              tile_gb=ISDF_TILE_GB, freq_indices=None,
                              team=1):
    """wc_ij[k, q] = B_i[:,q]^T [W(i.nu_k) - I] B_j[:,q] for each (i, j) of
    `pairs` (positions into Bps): the off-diagonal partner of
    `cd_screening_contraction_multi`, on the same factorization per
    frequency, and like it zero in the rows of the frequencies not computed.

    `streamed_pair_contraction`: each right member is solved once a
    frequency at full width and serves its diagonal pairs by column dots and
    its off-diagonal ones by GEMM tiles over column blocks
    (`pair_tile_plan`). Every entry is made by fixed shapes alone, so its bits
    are the same whichever pairs share the call and on any rank count.

    Bps may be a list (every slice here) or `OwnedSlices`, each slice on its
    owner alone; there `team` > 1 has each frequency's owner share it with
    the team - 1 ranks after it (`space_time.team_frequencies`), which take
    their part of the right members' solves. Every row of the output is
    computed on one rank either way."""
    nfreq, naux = cosft_wt.shape[0], proj_tau.shape[-1]
    if isinstance(Bps, OwnedSlices):
        if Bps.size > 1 and not isinstance(proj_tau, ProjRows):
            raise ValueError('slices held by their owners stream over the '
                             'ranks with proj(tau) held by rows (ProjRows)')
        slices, rounds = Bps, Bps.size > 1 and freq_indices is not None
    else:
        slices = OwnedSlices(len(Bps), Bps[0].shape if len(Bps) else (naux, 0))
        for i, B in enumerate(Bps):
            slices.put(i, B)
        rounds = False
    # a held frequency is its factor and the transient of its solve
    k0, k1 = frequency_blocks(nfreq, naux, tile_gb, live=2)[0]
    return streamed_pair_contraction(
        owned_frequency_blocks(proj_tau, cosft_wt, tile_gb, freq_indices,
                               team=team),
        k1 - k0, rounds, slices, pairs,
        [np.zeros((nfreq, slices.shape[1])) for _ in pairs], team=team)


def gram_pair_contraction(proj_tau, cosft_wt, Bps, pairs, numerics=None,
                          freq_indices=None, blocks=None, progress=None):
    """`cd_pair_contraction_multi`'s wc_ij of `pairs` by column-block Gram
    products: with 1 - chi0(i.nu_k) = U^T U (Cholesky),

        wc_ij[k, q] = Y_i[:, q]^T Y_j[:, q] - B_i[:, q]^T B_j[:, q],
        Y = U^-T B,

    for every member (a state of some pair) at once, a block of columns at a
    time: one triangular solve of the block's columns of every member (a
    wide right-hand side), then one GEMM a column over the members of each
    connected set of pairs. Each slice's columns move once a frequency group
    (one gather of the block over the ranks), where the streamed kernel
    fetches every left state again for each round of PAIR_TILE_MEMBERS
    right members: at many members the stage is that traffic. A factor
    Cholesky refuses is solved by LU for its frequency, Z = W B - B and
    wc = B^T Z a column, flagged as `screening_solver` does. The column
    blocks and frequency groups fit the layout's tile budget
    (`layout_tile_gb(numerics)`). progress: called
    as progress(done, total) after each frequency's solve of a column block,
    total this rank's frequencies times the column blocks.

    Every (pair, frequency) entry is made by one rank from shapes set by the
    pairs and the budget alone, so the bits do not depend on the rank count;
    they differ from the streamed kernel's in the last places (another
    association of the same products).

    Returns (ks, rows): the frequencies this rank owns (freq_indices,
    sorted; every one where None) and rows (npairs, len(ks), norb), pair
    n's row of frequency ks[m] at [n, m]: a rank holds its own frequencies
    alone."""
    tile_gb = layout_tile_gb(numerics)
    nfreq, naux = cosft_wt.shape[0], Bps.shape[0] if isinstance(
        Bps, OwnedSlices) else Bps[0].shape[0]
    if (blocks is None and isinstance(Bps, OwnedSlices) and Bps.size > 1
            and not isinstance(proj_tau, ProjRows)):
        raise ValueError('slices held by their owners gather over the ranks '
                         'with proj(tau) held by rows (ProjRows)')
    if not isinstance(Bps, OwnedSlices):
        held = OwnedSlices(len(Bps), Bps[0].shape if len(Bps) else (naux, 0))
        for i, B in enumerate(Bps):
            held.put(i, B)
        Bps = held
    rounds = Bps.size > 1 and freq_indices is not None
    pairs = [(int(i), int(j)) for i, j in pairs]
    norb = Bps.shape[1]
    if not pairs:
        return [], np.zeros((0, 0, norb))
    own = (list(range(nfreq)) if freq_indices is None
           else sorted(int(k) for k in np.atleast_1d(freq_indices)))
    slot = {k: m for m, k in enumerate(own)}
    rows = np.zeros((len(pairs), len(own), norb))
    members = sorted({i for ij in pairs for i in ij})
    at = {j: n for n, j in enumerate(members)}
    # connected sets of pairs: a Gram over each, not over every member
    root = list(range(len(members)))

    def find(a):
        while root[a] != a:
            root[a] = root[root[a]]
            a = root[a]
        return a
    for i, j in pairs:
        root[find(at[i])] = find(at[j])
    sets = {}
    for n in range(len(members)):
        sets.setdefault(find(n), []).append(n)
    sets = [np.array(v) for _, v in sorted(sets.items())]
    of_set = {int(n): (k, m) for k, v in enumerate(sets)
              for m, n in enumerate(v)}
    # a column costs the gathered block of every item, the members' columns,
    # their solve and both column-major copies
    per_col = (Bps.n + 3 * len(members)) * naux * 8 / BYTES_PER_GB
    width = int(max(1, min(norb, tile_gb // max(per_col, 1e-30))))
    k0, k1 = frequency_blocks(nfreq, naux, tile_gb, live=2)[0]
    eye = None
    if blocks is None:
        blocks = owned_frequency_blocks(proj_tau, cosft_wt, tile_gb,
                                        freq_indices)
    steps, done = len(own) * -(-norb // width), 0
    for group in frequency_groups(blocks, k1 - k0, rounds):
        factors = []
        for ks, blk in group:
            if eye is None and len(ks):
                eye = np.eye(blk.shape[-1])
            for m, k in enumerate(ks):
                factors.append((k, _gram_factor(eye - blk[m])))
        group = None
        for q0 in range(0, norb, width):
            q1 = min(q0 + width, norb)
            w = q1 - q0
            block = _gathered_columns(Bps, q0, q1)
            B = np.ascontiguousarray(
                block[members].transpose(1, 0, 2)).reshape(naux, -1)
            block = None
            Bt = [np.ascontiguousarray(
                B.reshape(naux, len(members), w)[:, v].transpose(2, 1, 0))
                for v in sets]
            for k, (kind, f) in factors:
                if kind == 'chol':
                    Y = scipy.linalg.solve_triangular(
                        f, B, trans='T', check_finite=False)
                else:
                    Y = scipy.linalg.lu_solve(f, B, check_finite=False) - B
                Y = Y.reshape(naux, len(members), w)
                gram = []
                for v, bt in zip(sets, Bt):
                    yt = np.ascontiguousarray(Y[:, v].transpose(2, 1, 0))
                    if kind == 'chol':
                        g = (np.matmul(yt, yt.transpose(0, 2, 1))
                             - np.matmul(bt, bt.transpose(0, 2, 1)))
                    else:
                        g = np.matmul(bt, yt.transpose(0, 2, 1))
                    gram.append(g)
                    yt = None
                Y = None
                m = slot[k]
                for n, (i, j) in enumerate(pairs):
                    (si, a), (_, b) = of_set[at[i]], of_set[at[j]]
                    rows[n, m, q0:q1] = gram[si][:, a, b]
                gram = None
                done += 1
                if progress is not None:
                    progress(done, steps)
            B = Bt = None
    return own, rows


def _gram_factor(eps_mat):
    """('chol', U) with U^T U = eps_mat, or ('lu', LU factors) where
    Cholesky refuses it, flagged as `screening_solver` does."""
    try:
        return 'chol', scipy.linalg.cholesky(eps_mat, lower=False,
                                             check_finite=False)
    except np.linalg.LinAlgError:
        flag('screening_not_positive_definite',
             '1 - chi0(i.nu) is not positive definite, which no real '
             'symmetric gauge of the imaginary-axis chi0 allows; solved by LU '
             'instead of Cholesky', ScreeningNotPositive)
        return 'lu', scipy.linalg.lu_factor(eps_mat)


def _gathered_columns(Bps, q0, q1):
    """Columns q0..q1 of every item of `Bps` on every rank, (n, naux,
    q1 - q0): each owner's bits, verbatim, in one gather over the ranks."""
    naux, w = Bps.shape[0], q1 - q0
    out = np.empty((Bps.n, naux, w))
    for i in Bps.mine():
        out[i] = Bps.held[i][:, q0:q1]
    return allgather_rows(out, Bps.comm)


def frequency_groups(blocks, cap, rounds):
    """The frequency blocks of `owned_frequency_blocks` or `ProjRows.blocks`
    in groups of at most `cap` frequencies a rank, every rank the same
    groups. rounds: the blocks are rounds over the ranks (`freq_indices`
    given on several ranks), one frequency a rank each; otherwise a block
    counts its length, the same on every rank."""
    group, weight = [], 0
    for b in blocks:
        group.append(b)
        weight += 1 if rounds else len(b[0] if isinstance(b, tuple)
                                       else b.block)
        if weight >= cap:
            yield group
            group, weight = [], 0
    if group:
        yield group


def column_blocks(norb, width=PAIR_COLUMN_BLOCK):
    """[(q0, q1)] of the orbital axis in fixed blocks of `width` (the last
    shorter): set by norb alone."""
    return [(q0, min(q0 + width, norb)) for q0 in range(0, norb, width)]


@dataclass
class PairTilePlan:
    """Who makes which entry of `streamed_pair_contraction`, from the pairs
    and the team alone (the same on every rank).

    diagonal: {j: [n]} the positions n of the pairs (j, j); tiles:
    {(a, c): [(n, i, j)]} the off-diagonal pairs (i, j) by tile, left chunk
    a = i // rows, right chunk c = j // cols; left: {a: [i]} the states of
    each left chunk some off-diagonal pair reads; members: the right members
    (j of every pair). A right chunk with a tile is solved by colour
    c % team, its members together; a member of no tiled chunk alone, by
    colour j % team."""

    rows: int
    cols: int
    team: int
    diagonal: dict
    tiles: dict
    left: dict
    members: list

    def tiled(self, c):
        return any(cc == c for _, cc in self.tiles)

    def lefts(self, c):
        """The left chunks of right chunk c's tiles."""
        return sorted(a for a, cc in self.tiles if cc == c)

    def queues(self):
        """(alone, chunks): per colour, the members solved one at a time and
        the tiled right chunks [(c, [j])], each in order."""
        alone = [[] for _ in range(self.team)]
        chunks = [[] for _ in range(self.team)]
        for j in self.members:
            c = j // self.cols
            if not self.tiled(c):
                alone[j % self.team].append(j)
            elif chunks[c % self.team] and chunks[c % self.team][-1][0] == c:
                chunks[c % self.team][-1][1].append(j)
            else:
                chunks[c % self.team].append((c, [j]))
        return alone, chunks


def pair_tile_plan(pairs, team=1, rows=PAIR_TILE_STATES,
                   cols=PAIR_TILE_MEMBERS):
    """The `PairTilePlan` of `pairs` [(i, j)] for a team of `team`."""
    diagonal, tiles = {}, {}
    for n, (i, j) in enumerate(pairs):
        i, j = int(i), int(j)
        if i == j:
            diagonal.setdefault(j, []).append(n)
        else:
            tiles.setdefault((i // rows, j // cols), []).append((n, i, j))
    left = {}
    for i in sorted({i for t in tiles.values() for _, i, _ in t}):
        left.setdefault(i // rows, []).append(i)
    members = sorted({int(j) for _, j in pairs})
    return PairTilePlan(rows, cols, team, diagonal, tiles, left, members)


def tile_products(tiles, kernel=PAIR_TILE_KERNEL):
    """[out] of the tiles [(left, right)]: out[c] = left[:, c, :]^T
    right[:, c, :] for every column c, left (naux, w, rows), right (naux, w,
    cols), out (w, rows, cols). One GEMM a column, each of the same shape,
    so an entry's bits are set by the shapes and its position, never by the
    other rows or columns or by how the columns are dealt.
    'one_thread': every tile's columns dealt over the process's threads
    (`row_map`) with BLAS at one thread, the limit taken once for the list
    (its entry costs a pool scan); 'threaded': one after another on the
    BLAS pool."""
    if kernel not in PAIR_TILE_KERNELS:
        raise ValueError(f'tile kernel {kernel!r}: one of {PAIR_TILE_KERNELS}')
    outs = [np.empty((left.shape[1], left.shape[2], right.shape[2]))
            for left, right in tiles]
    w = [left.shape[1] for left, _ in tiles]
    starts = np.concatenate([[0], np.cumsum(w)]).astype(int)

    def columns(x0, x1):
        t = int(np.searchsorted(starts, x0, side='right')) - 1
        for x in range(x0, x1):
            while x >= starts[t + 1]:
                t += 1
            left, right = tiles[t]
            c = x - starts[t]
            np.matmul(left[:, c, :].T, right[:, c, :], out=outs[t][c])

    total = int(starts[-1])
    if not total:
        return outs
    if kernel == 'threaded':
        columns(0, total)
        return outs
    with blas_single_threaded():
        row_map(columns, total, budget())
    return outs


def streamed_pair_contraction(blocks, cap, rounds, Bps, pairs, out, team=1,
                              kernel=PAIR_TILE_KERNEL):
    """`cd_pair_contraction_multi` on `OwnedSlices`, into out: a rank
    factorizes a group of at most `cap` of its frequencies
    (`frequency_groups` over `blocks`); then at each frequency of the group

        Z_j = [W - I] B_j                    (one full-width solve a member)
        wc_jj[k] = column dots of B_j and Z_j
        wc_ij[k, block] = B_i[:, block]^T Z_j[:, block] a column, by tiles

    The members pass in rounds: first those of no tiled chunk, one a colour
    (`OwnedSlices.fetch_batch`), each solved alone; then the tiled right
    chunks of PAIR_TILE_MEMBERS states, one a colour, whose members are
    solved together and held while the left states pass by, a tile of
    PAIR_TILE_STATES states and PAIR_COLUMN_BLOCK columns at a time
    (`OwnedSlices.fetch_columns`, the same on every rank). A rank holds the
    group's factors, its round's members and their Z, and one left tile; no
    slice list is whole on any rank. Over ranks the blocks are `ProjRows`',
    which every rank walks in step, so the fetches are collective.

    A solve is of a whole slice, the shape of the slice alone, and the tile
    GEMMs are cut by the states' positions and the constants, so every
    entry's bits are the same whichever pairs share the call and on any rank
    count. team > 1: a frequency's owner shares its chi0 with the team - 1
    ranks after it (`shared_with_helpers`), each of which factorizes it too;
    each (pair, frequency) entry is computed by one rank."""
    comm = Bps.comm if isinstance(Bps, OwnedSlices) else None
    rank = 0 if comm is None else comm.Get_rank()
    member = rank % team
    plan = pair_tile_plan(pairs, team)
    alone, chunks = plan.queues()
    naux, norb = Bps.shape[0], Bps.shape[1]
    eye = None
    for group in frequency_groups(blocks, cap, rounds):
        solves = []
        for g, (ks, blk) in enumerate(group):
            ks, blk = shared_with_helpers(ks, blk, team, comm)
            if eye is None and len(ks):
                eye = np.eye(blk.shape[-1])
            solves += [(k, screening_solver(eye - blk[m]))
                       for m, k in enumerate(ks)]
            group[g] = blk = None
        for t in range(max((len(q) for q in alone), default=0)):
            items = [q[t] if t < len(q) else None for q in alone]
            Bj = Bps.fetch_batch(items, team)[member] if team > 1 else \
                Bps.fetch(items[0])
            if items[member] is not None:
                _solve_members(solves, {items[member]: Bj}, plan, out)
            Bj = None
        for t in range(max((len(q) for q in chunks), default=0)):
            mine = chunks[member][t] if t < len(chunks[member]) else None
            held = {}
            for s in range(plan.cols):
                items = [q[t][1][s] if t < len(q) and s < len(q[t][1])
                         else None for q in chunks]
                if all(i is None for i in items):
                    continue
                got = (Bps.fetch_batch(items, team)[member] if team > 1
                       else Bps.fetch(items[0]))
                if items[member] is not None:
                    held[items[member]] = got
                got = None
            Z = _solve_members(solves, held, plan, out)
            held = None
            lefts = sorted({a for q in chunks if t < len(q)
                            for a in plan.lefts(q[t][0])})
            _tiles_of_round(Bps, plan, out, Z, mine, lefts, solves, naux,
                            norb, kernel)
            Z = None
        solves = None
    return out


def _solve_members(solves, held, plan, out):
    """{k: {j: Z_j}} at each frequency of `solves` for the members held
    ({j: B_j}), Z_j = [W - I] B_j by one full-width solve, and their diagonal
    pairs by column dots into out. The slices are finite (the fit made them)
    and the factor was scanned when it was made, so scipy's scan is skipped
    (`screening_solver`). A member of no tile keeps no Z."""
    Z = {}
    for k, solve in solves:
        for j, Bj in held.items():
            z = solve(Bj, check_finite=False) - Bj
            for n in plan.diagonal.get(j, ()):
                out[n][k] = np.einsum('Pq,Pq->q', Bj, z)
            if plan.tiled(j // plan.cols):
                Z.setdefault(k, {})[j] = z
            z = None
    return Z


def _tiles_of_round(Bps, plan, out, Z, mine, lefts, solves, naux, norb,
                    kernel):
    """The tiles of this rank's right chunk `mine` ((c, [j]) or None) of a
    round: every left chunk in `lefts` (every rank the same) passes by a
    column block at a time (collective fetches), and the chunk's tiles with
    it are made at each frequency by `tile_products`."""
    c = None if mine is None else mine[0]
    want = set() if c is None else set(plan.lefts(c))
    for q0, q1 in column_blocks(norb):
        w = q1 - q0
        right = {}
        if c is not None:
            for k, _ in solves:
                r = np.zeros((naux, w, plan.cols))
                for j, z in Z.get(k, {}).items():
                    r[:, :, j - c * plan.cols] = z[:, q0:q1]
                right[k] = r
        for a in lefts:
            left = np.zeros((naux, w, plan.rows))
            for i in plan.left[a]:
                left[:, :, i - a * plan.rows] = Bps.fetch_columns(i, q0, q1)
            if a not in want:
                continue
            ks = [k for k, _ in solves]
            for k, prod in zip(ks, tile_products(
                    [(left, right[k]) for k in ks], kernel)):
                for n, i, j in plan.tiles[(a, c)]:
                    out[n][k, q0:q1] = prod[:, i - a * plan.rows,
                                            j - c * plan.cols]
            left = None
        right = None


def residue_route_auto(grid, eps, nocc, start, tol, margin=RESIDUE_FREQ_MARGIN):
    """'none' | 'laplace' | 'explicit' for the pole set at the start point
    (`qp_start`).

    Laplace when the grid carries every residue frequency plus `margin` to the
    backend's tolerance; explicit otherwise. The rule is deliberately made
    from the START point so that finite differences of the energy, which re-run
    the decision at every displaced geometry, land on one branch.
    """
    expected = residue_set(eps, nocc, start)
    if not expected:
        return 'none'
    freqs = [abs(eps[q] - start) + margin for q, _ in expected]
    ok = all(laplace_representation_error(grid, eps, nocc, f) < tol for f in freqs)
    return 'laplace' if ok else 'explicit'


def sigma_cd(p, omega, Bp, eps, nocc, nu_points, nu_weights, residues=None,
             wbp=None, eta=0.0, wc=None, C_ov=None, real_screening=None):
    """Sigma^c_pp(omega) by contour deformation, from the state's slice Bp.

    residues:       the frozen pole set from `residue_set`; recomputed at omega
                    when omitted, which is right for a scan and wrong for a
                    gradient.
    wc / wbp:       the imaginary-axis screening, contracted
                    (`screening_contraction`) or as W(i.nu) Bp. With neither it
                    is built here from C_ov, explicitly, at O(N^4) per frequency.
    real_screening: the backend the residues take W(real freq) from (module
                    docstring); None with C_ov given means the explicit one.
    C_ov:           B[:, occ, virt] as (naux, nocc*nvirt), for the explicit
                    imaginary-axis screening and the explicit residue backend.
    """
    de = omega - eps
    if wc is None:
        if wbp is None:
            require_three_index(C_ov, 'the imaginary-axis screening without wbp or wc')
            wc = wc_explicit(Bp, C_ov, ov_energies(eps, nocc), nu_points)
        else:
            wc = screening_contraction(Bp, wbp)
    c, _ = cd_integral_weights(de, nu_points, nu_weights)
    s_int = -float(np.einsum('kq,kq->', c, wc)) / np.pi

    res = residue_set(eps, nocc, omega) if residues is None else residues
    s_res = 0.0
    if res:
        rs = residue_backend(real_screening, C_ov, eps, nocc, eta)
        for q, weight in res:
            b = Bp[:, q]
            y = rs.apply(abs(eps[q] - omega), b)
            s_res += weight * (b @ y - b @ b)
    return s_int + s_res


def sigma_cd_slope(p, omega, Bp, eps, nocc, nu_points, nu_weights, residues, wc,
                   eta=0.0, C_ov=None, real_screening=None):
    """dSigma^c_pp/domega at fixed (eps, Bp), residue set frozen -- closed form.

    The integral term's only omega dependence is in its weights
    (`cd_integral_weights`), so its slope costs nfreq x norb given wc. A
    residue evaluates W at |eps_q - omega|, so its slope is the frequency
    derivative of the screening, W [dchi0/dfreq] W, contracted with Bp[:,q] on
    both sides: one W build per residue, as the value itself costs.

    This is the slope that sets Z, and it has to be exact: Z multiplies the
    whole gradient. A central-difference probe of Sigma has an O(dw^2)
    truncation error against a third derivative that a nearby particle-hole
    pole makes enormous; at 0.016 Ha clearance on water/cc-pVDZ it put 1.1e-5
    on Z and therefore on every component of the adjoint, with a step scan flat
    across three decades -- the signature of a constant factor, not of a
    differencing error.
    """
    _, dc = cd_integral_weights(omega - eps, nu_points, nu_weights)
    slope = -float(np.einsum('kq,kq->', dc, wc)) / np.pi
    if residues:
        rs = residue_backend(real_screening, C_ov, eps, nocc, eta)
        for q, weight in residues:
            gap = eps[q] - omega
            freq = abs(gap)
            y = rs.apply(freq, Bp[:, q])
            slope -= weight * rs.slope(freq, y) * np.sign(gap)
    return slope


def qp_energy_cd(p, Bp, eps, nocc, nu_points, nu_weights, xc_correction=0.0,
                 tol=QP_ROOT_TOL, max_iter=QP_ROOT_MAX_ITER,
                 follow=None, wbp=None, wc=None, C_ov=None,
                 eta=0.0, real_screening=None, branch=None, rescan=True):
    """(eps^QP_p, Z_p, residues) from w = eps_p + <Sigma_x - v_xc> + Sigma^c(w).

    The one root finder of `Solvers.qp_equation` (`solve_qp_equation_scan`):
    a pole-aware scan of the windows about the bare level eps_p +
    xc_correction, every bracketed root refined by Newton on the closed-form
    slope (`sigma_cd_slope`) safeguarded by its bracket, and the root of
    largest Z kept; with `follow` (a walk's previous root) the root of the
    scan nearest it, whatever its weight, its branch handed to the dict
    `branch` (`solve_qp_equation_scan`); rescan=False reports no largest
    weight beside a followed root below QP_WINDOW_Z_MIN (its window is not
    rescanned: a state with no quasiparticle at the reference). The
    residue set is re-decided at every point and FROZEN at the root -- the
    gradient must differentiate one fixed analytic branch. Sigma^c_pp is a
    sum of poles of positive weight, so a sign change where the residual
    falls is one of its poles and is not refined (`positive_weight`). Sigma
    is continuous through every orbital energy, the Lorentzian a pole of G puts on the
    contour being integrated in closed form (`cd_integral_weights`), so the
    scan needs no distance from them. A frequency the residue backend refuses
    (`ResidueRefused`) counts as unknown; a quasiparticle found elsewhere
    stands, otherwise the refusal is raised. Z = 1/(1 - dSigma/domega) comes
    from the same slope; at a point where the value was evaluated it reuses
    the value's W(freq) Bp[:, q] (`_PointApplies`). xc_correction is zero on
    a Hartree-Fock reference.

    The imaginary-axis screening enters as wc (nfreq x norb, all that is ever
    needed of it), as wbp contracted once here, or -- with neither -- explicitly
    from C_ov, O(N^4) per frequency and contracted ONCE rather than once per
    evaluation.
    """
    if wc is None:
        if wbp is not None:
            wc = screening_contraction(Bp, wbp)
        else:
            require_three_index(C_ov, 'the imaginary-axis screening without wbp or wc')
            wc = wc_explicit(Bp, C_ov, ov_energies(eps, nocc), nu_points)
    if real_screening is not None or C_ov is not None:
        real_screening = _PointApplies(
            residue_backend(real_screening, C_ov, eps, nocc, eta),
            2 * len(eps))
    common = dict(eta=eta, C_ov=C_ov, real_screening=real_screening)

    def residual(w):
        return w - eps[p] - xc_correction - sigma_cd(
            p, w, Bp, eps, nocc, nu_points, nu_weights,
            residues=residue_set(eps, nocc, w), wc=wc, **common)

    def fprime(w):
        return 1.0 - sigma_cd_slope(p, w, Bp, eps, nocc, nu_points,
                                    nu_weights, residue_set(eps, nocc, w), wc,
                                    **common)

    w, z = solve_qp_equation_scan(
        residual, fprime, float(eps[p] + xc_correction), follow=follow,
        tol=tol, max_iter=max_iter, label=f'orbital {p}',
        refusals=(ResidueRefused,), out=branch, positive_weight=True,
        rescan=rescan)
    return w, z, residue_set(eps, nocc, w)


def cd_grid_range(eps, nocc, e_min_below_gap=None, pair_energies=None):
    """(e_min, e_max) the contour's imaginary-time grid is fitted on.

    e_min reaches BELOW the particle-hole gap, to gap - e_min_below_gap and by
    default to half the gap, because a residue needs the cosh transform of
    proj(tau) at a real frequency w' and therefore the grid's 1/y fit down to
    gap - w'. A shift that eats the whole gap is refused here rather than
    handed to a quadrature as e^{-y tau} at y <= 0, which nothing represents.

    Separate from `cd_frequency_grid` so that a caller recording WHAT RANGE a
    surface was fitted on reads the same rule the grid was built from.

    pair_energies: the screening's particle-hole energies when they are not
    the ones (eps, nocc) spans -- both spins of an unrestricted reference; the
    range and the default shift then follow them.
    """
    if pair_energies is not None:
        d = np.asarray(pair_energies, float)
        gap, e_max = float(d.min()), float(d.max())
        shift = 0.5 * gap if e_min_below_gap is None else float(e_min_below_gap)
    else:
        eps = np.asarray(eps, float)
        gap, e_max, _ = particle_hole_window(eps, nocc)
        shift = (gap_scaled_w0(eps, nocc) if e_min_below_gap is None
                 else float(e_min_below_gap))
    if gap - shift <= 0:
        raise ValueError(f'e_min_below_gap {shift} exceeds the gap {gap:.4f}: '
                         f'the imaginary-time grid would be asked to represent '
                         f'e^{{-y tau}} at y <= 0, which no quadrature does.')
    return gap - shift, e_max


def cd_frequency_grid(eps, nocc, ntau=CD_NTAU, nfreq_cd=CD_NFREQ, w0_cd=None,
                      e_min_below_gap=None, pair_energies=None):
    """(nu, nu_weights, grid, w0) of the contour-deformation quadrature.

    The nu axis is Gauss-Legendre scaled to w0, which defaults to half the
    particle-hole gap: the integrand's Lorentzian (omega - eps_q) /
    [(omega - eps_q)^2 + nu^2] varies on the scale of the quasiparticle
    correction, and tying the grid to the gap makes one point count serve
    systems whose spectra differ by an order of magnitude.

    `grid` carries that axis as its frequency side, so chi0(i.nu) is a fixed
    linear combination of proj(tau) through `grid.cosft_wt`. Its tau axis
    reaches BELOW the gap, to e_min = gap - e_min_below_gap and by default to
    half the gap, because a residue needs the cosh transform of proj(tau) at a
    real frequency w' and therefore the grid's 1/y fit down to gap - w'. The
    cosine transform alone would want only [gap, e_max], and widening the range
    costs time points -- which is why `CD_NTAU` is 24 and not the 18 the
    imaginary axis alone converges at.

    pair_energies: see `cd_grid_range`; w0 is then half their smallest.
    """
    e_min, e_max = cd_grid_range(eps, nocc, e_min_below_gap, pair_energies)
    if w0_cd is not None:
        w0 = float(w0_cd)
    elif pair_energies is not None:
        w0 = 0.5 * float(np.min(pair_energies))
    else:
        w0 = gap_scaled_w0(eps, nocc)
    nu, nu_weights = gauss_legendre_grid(int(nfreq_cd), w0=w0)
    grid = TimeFrequencyGrid.minimax_split(int(ntau), e_min, e_max, nu,
                                           nu_weights, with_sine=False,
                                           with_inverse=False)
    return nu, nu_weights, grid, w0


def qp_starts(eps, nocc, states):
    """The start point (`qp_start`) of each state of a fresh solve: eps_p
    pushed QP_POLE_OFFSET toward the chemical potential, where the pole
    condition is read before any root is known. `gradients.gwbse.qp_space_time`
    reads the same point for a state it has frozen nothing for."""
    return np.array([qp_start(eps, int(p), nocc)
                     for p in np.atleast_1d(states)])


def static_term(xc_correction, si):
    """The static term <p|Sigma_x - v_xc|p> + Sigma^env_pp the si-th state of
    a set is solved with: one entry per state, or one scalar for all."""
    return (float(np.asarray(xc_correction).ravel()[si])
            if np.ndim(xc_correction) else float(xc_correction))


def contour_state_root(route, p, Bp, wc, eps, nocc, nu_points, nu_weights,
                       xc_correction, real_screening=None, pole_model=None,
                       tol=QP_ROOT_TOL, follow=None, branch=None,
                       rescan=True):
    """(root, Z, residues swept) of orbital p on one contour grid: the pole
    model's roots on pole_model = (poles, amplitudes) for route 'sop', the
    contour's equation on wc with `real_screening` for the residues
    otherwise; both by the one root finder of `Solvers.qp_equation`.
    follow, branch: a walk's previous root and the dict its branch is handed
    to, on either route; rescan: `qp_energy_cd`'s, the contour's only."""
    if route == 'sop':
        poles, amplitudes = pole_model
        w_star, z = qp_energy_sop(p, amplitudes, poles, eps, nocc,
                                  xc_correction=xc_correction, tol=tol,
                                  follow=follow, branch=branch)
        return w_star, z, []
    return qp_energy_cd(
        p, Bp, eps, nocc, nu_points, nu_weights, xc_correction=xc_correction,
        tol=tol, wc=wc, real_screening=real_screening, follow=follow,
        branch=branch, rescan=rescan)


def _laplace_representation_error(real_screening, eps, omega, residues):
    """The worst bare-quadrature error the cosh transform was read at.

    The measurable behind the route's validity: a residue's W comes out of
    proj(tau) only while the grid's 1/y fit still carries every pair energy
    d -/+ |eps_q - omega|, and this is that fit's residual at the frequencies
    the converged root actually asked for. None where no residue was swept.
    """
    if not residues:
        return None
    return max(real_screening.representation_error(abs(eps[q] - omega))
               for q, _ in residues)


def _contour_roots(continuation, states, starts, admission, Bps, wcs, eps,
                   nocc, nu, nu_weights, xc_correction, n_poles, sop_stride,
                   real_screening, pair_energies=None):
    """(roots, pole strengths, per-state records) for one contour grid."""
    roots = np.zeros(len(states))
    pole_strengths = np.zeros(len(states))
    records = []
    supports = ({} if continuation != 'sop' else
                degenerate_state_supports(states, wcs, nu, eps, nocc,
                                          n_poles=n_poles, stride=sop_stride,
                                          pair_energies=pair_energies))
    for i, p in enumerate(states):
        p, start = int(p), float(starts[i])
        xc_p = static_term(xc_correction, i)
        error = None
        route = 'sop' if continuation == 'sop' else 'contour'
        pole_model = ((supports[i], supports[i].amplitudes(wcs[i], nu))
                      if route == 'sop' else None)
        try:
            w_star, z, residues = contour_state_root(
                route, p, Bps[i], wcs[i], eps, nocc, nu, nu_weights, xc_p,
                real_screening=real_screening, pole_model=pole_model)
        except ValueError as refusal:
            # The cubic backend refuses a residue frequency its grid does
            # not carry, and names the frequency; the state is what the
            # caller asked for and only this loop knows it.
            if continuation != 'laplace':
                raise
            raise ResidueRefused(
                f"continuation='laplace' cannot serve orbital {p}: its "
                f"contour sweeps a residue the imaginary-time grid does "
                f"not represent. {refusal}") from refusal
        if continuation == 'laplace':
            error = _laplace_representation_error(real_screening, eps,
                                                  w_star, residues)
        roots[i] = w_star
        pole_strengths[i] = z
        records.append({'state': p, 'qp_start': start,
                        'residues': len(residues),
                        'representation_error': error,
                        'sop_admits': bool(admission[i][0]),
                        'sop_reach': float(admission[i][1])})
    return roots, pole_strengths, records


def solve_qp_energy_contour(mf, mol, nocc, states, continuation='cd',
                            numerics=None, w0_cd=None,
                            auxbasis=None, radii=None, counts=None,
                            factors=None, grid_accuracy=None, sigma_x='mf',
                            dm_correction=None, eps_anchor=None,
                            spin_channel='alpha'):
    """(quasiparticle energies in eV, pole strengths, diagnostics), no continuation.

    GW@RPA on a density-fitted reference, the same quantity as
    `calc_qp_energy(selfenergy='GW', polarizability='RPA')` and the peer of
    `space_time.solve_qp_energy_space_time`, which reaches the real axis by
    Pade instead. In a continuum the self-energy is screened with the bare
    interaction and the environment enters as the Eq. (18) shift, exactly as on
    that route, so the continuations differ in how they leave the imaginary
    axis and in nothing else. Three ways off the imaginary axis live here:

      'cd'      the contour deformation of the module docstring -- exact for
                any state, and O(N^4) per residue because each one evaluates W
                at a real frequency.
      'laplace' the same contour, with each residue's W from the cosh
                transform of the proj(tau) the integral term already built:
                O(N^3), and defined only below the particle-hole gap, where
                the transform exists. A residue the tau grid does not carry is
                refused by name rather than served from the other backend.
      'sop'     W modelled by `n_poles` auxiliary poles, Sigma_c closed form,
                no real-frequency screening at all; refuses the states
                the pole condition excludes (`sum_over_poles.compressible`).

    Every root comes from the one bracket-and-refine finder of
    `Solvers.qp_equation`, the largest Z kept, and Z = 1/(1 - dSigma/domega)
    from the same closed-form slope that refines it, so it is the derivative
    of the equation that was solved.

    An environment attached to `mf` that dresses the interaction makes all
    three screen with W[v] and adds the Eq. (18) shift to the static term
    (`reaction_field.separable_gauge_transform`).

    states:      the orbitals to solve; one proj(tau), one contour grid and one
                 exchange build serve all of them.
    auxbasis:    the auxiliary basis of the fit, and of the bare-gauge
                 transform in a continuum: with `factors` handed in it must
                 name theirs.
    numerics:    the choices (`Numerics`; None for the defaults), the
                 chain's own fields: `quadrature.ntau_gw` imaginary-time
                 points behind the grid (`cd_frequency_grid`),
                 `quadrature.nfreq_cd` contour-deformation quadrature points
                 (None: CD_NFREQ; never resized: a root beside an orbital
                 energy, its own included, is integrated in closed form,
                 `cd_integral_weights`), `quadrature.e_min_below_gap`, the
                 pole model's `qp.n_poles` and `qp.sop_stride` (None:
                 SOP_FIT_STRIDE), and `layout.tile_gb` (None: ISDF_TILE_GB).
    sigma_x:     which K builds the static exchange, see
                 `qp_solve.static_exchange_diagonal`.
    eps_anchor:  the eps_p anchoring w = eps_p + <Sigma_x - v_xc> +
                 Re Sigma_c(w) when it differs from the spectrum that builds
                 G, P0 and W -- the evGW case. It shifts the right-hand side by
                 a constant and nothing else, so it enters as an addition to
                 the static correction and leaves the residue set and the
                 start point, which belong to the poles of G, on the mean
                 field.
                 Unrestricted: (2, nmo), read at the channel's row.
    spin_channel: on an unrestricted reference (nocc = (nalpha, nbeta)), the
                 channel solved. W is ONE object from chi0_alpha + chi0_beta,
                 each spin in its own collocation X_ao C_s: proj(tau) is
                 `spin_summed`, the explicit residue backend reads both
                 particle-hole blocks side by side, and the grid, the pole
                 model's bounds and the compression test follow the pair
                 energies of both spins. G, the residue set, the root search,
                 the static exchange and the Eq. (18) shift are the
                 channel's own.
    """
    refuse_surface_self_energy(
        numerics, 'solve_qp_energy_contour',
        "continuation='cd', 'laplace' or 'sop' names the self-energy.")
    numerics = numerics_or_default(numerics)
    q, qp = numerics.quadrature, numerics.qp
    ntau, e_min_below_gap = q.ntau_gw, q.e_min_below_gap
    nfreq_cd = CD_NFREQ if q.nfreq_cd is None else q.nfreq_cd
    n_poles = qp.n_poles
    sop_stride = SOP_FIT_STRIDE if qp.sop_stride is None else qp.sop_stride
    tile_gb = (ISDF_TILE_GB if numerics.layout.tile_gb is None
               else numerics.layout.tile_gb)
    if continuation not in ('cd', 'laplace', 'sop'):
        raise ValueError(f"solve_qp_energy_contour runs continuation='cd', "
                         f"'laplace' or 'sop', not {continuation!r}")

    require_closed_shell_or_unrestricted(mf, 'solve_qp_energy_contour', mol=mol)
    unrestricted = isinstance(mf, pyscf_scf.uhf.UHF)
    spin = spin_index(spin_channel) if unrestricted else None
    eps = get_orbital_energies(mf, representation='spatial')
    pairs = None
    if unrestricted:
        spectra = tuple(np.asarray(e, float) for e in eps)
        noccs = tuple(int(n) for n in nocc)
        pairs = np.concatenate([ov_energies(e, n)
                                for e, n in zip(spectra, noccs)])
        eps, nocc = spectra[spin], noccs[spin]
    states = np.atleast_1d(states).astype(int)
    mu = particle_hole_window(eps, nocc)[2]

    # The start points, and the compression test taken on them. The pole
    # condition needs the spectrum alone, so a state the pole model cannot
    # carry is refused HERE -- discovering it after the tau sweep is the
    # whole route spent on a refusal.
    starts = qp_starts(eps, nocc, states)
    admission = [compressible(float(w), eps, nocc, pair_energies=pairs)
                 for w in starts]
    if continuation == 'sop':
        for p, start, (admits, reach) in zip(states, starts, admission):
            if not admits:
                raise ValueError(
                    f"continuation='sop' cannot serve orbital {int(p)}: its "
                    f'start point {start:.4f} Ha sweeps a pole '
                    f'{reach:.3f} particle-hole gaps away, and the pole '
                    f'condition admits only reach < 1. Beyond it one '
                    f'excitation of W is resonant, the individual poles matter '
                    f'rather than their envelope and no number of them '
                    f"converges; use continuation='cd'.")

    parts = (tuple(factors) if factors is not None else
             separable_factors(mf, mol, auxbasis=auxbasis, radii=radii,
                               counts=counts, grid_accuracy=grid_accuracy,
                               numerics=numerics))
    X_mo, D = parts[:2]
    if unrestricted:
        if len(parts) < 3 or parts[2] is None:
            raise ValueError(
                'an unrestricted reference needs the AO collocation of the '
                'factors, (X_mo, D, X_ao[, coords]): each spin projects it on '
                'its own orbitals')
        X_mos = [parts[2] @ c for c in mf.mo_coeff]
        X_mo = X_mos[spin]
    del parts                     # the AO collocation is not held past here

    # A continuum rides Duchemin et al.'s Eq. (18), as on the Pade route: the
    # static screening in the factors' own (dressed) gauge gives the shift, and
    # the self-energy then screens with the BARE interaction, D @ transform.
    # Screening Sigma with the dressed factors AND adding a static term would
    # count the same polarization twice.
    reaction_field = None
    transform = separable_gauge_transform(mol, environment_of(mf),
                                          auxbasis=auxbasis)
    if transform is not None:
        static_grid = static_screening_grid(
            spectra if unrestricted else eps, noccs if unrestricted else nocc,
            ntau=q.ntau_w, tau_target=q.tau_target)
        if unrestricted:
            w_static = static_screening_matrix_unrestricted(
                X_mos, D, spectra, noccs, static_grid)
            reaction_field = np.array([
                separable_quasiparticle_shift(X, D, w_static, transform, n)
                for X, n in zip(X_mos, noccs)])
        else:
            w_static = static_screening_matrix(X_mo, D, eps, nocc,
                                               static_grid, mu=mu)
            reaction_field = separable_quasiparticle_shift(X_mo, D, w_static,
                                                           transform, nocc)
        D = D @ transform

    # <Sigma_x - v_xc>_pp: one exchange build for the whole window, zero to
    # round-off on a gas-phase Hartree-Fock reference. In a continuum the
    # Eq. (18) shift is added to the roots after the solve (G0W0), or carried
    # here on an evGW cycle (`reaction_field.shift_after_solve`).
    after = reaction_field is not None and shift_after_solve(eps_anchor)
    xc_correction = static_exchange_diagonal(
        mf, mol, states, dm_correction=dm_correction, exchange=sigma_x,
        reaction_field=None if after else reaction_field, spin=spin,
        reaction_field_after_solve=after)
    if eps_anchor is not None:
        anchor = channel_anchor(eps_anchor, eps.size,
                                spin if unrestricted else None)
        xc_correction = xc_correction + (anchor[states] - eps[states])

    # The residue term's backend, built only where a residue can ask for it:
    # the pole model never evaluates W off the imaginary axis. The explicit one
    # holds C_ov, which depends on no state and on no grid; the cubic one reads
    # proj(tau) and is built from it below.
    real_screening = None
    if continuation == 'cd' and unrestricted:
        # both spins' particle-hole blocks side by side, each at 1/sqrt(2):
        # the backend's restricted factor 2 then counts every pair once
        C_ov = np.hstack([three_index_ov(X, D, e, n, tile_gb=tile_gb)
                          for X, e, n in zip(X_mos, spectra, noccs)])
        real_screening = ExplicitRealScreening(C_ov / np.sqrt(2.0), eps, nocc,
                                               pair_energies=pairs)
    elif continuation == 'cd':
        real_screening = ExplicitRealScreening(
            three_index_ov(X_mo, D, eps, nocc, tile_gb=tile_gb), eps, nocc)

    nfreq = int(nfreq_cd)
    nu, nu_weights, grid, w0 = cd_frequency_grid(
        eps, nocc, ntau=ntau, nfreq_cd=nfreq, w0_cd=w0_cd,
        e_min_below_gap=e_min_below_gap, pair_energies=pairs)
    if unrestricted:
        proj_tau = spin_summed(polarizability_projected_sweep, X_mos, D,
                               spectra, noccs, grid.tau_points,
                               tile_memory_gb=tile_gb)
    else:
        proj_tau = polarizability_projected_sweep(X_mo, D, eps, nocc,
                                                  grid.tau_points, mu=mu,
                                                  tile_memory_gb=tile_gb)
    Bps = [three_index_slice(X_mo, D, int(p), tile_gb=tile_gb)
           for p in states]
    wcs = cd_screening_contraction_multi(proj_tau, grid.cosft_wt, Bps,
                                         tile_gb=tile_gb)
    if continuation == 'laplace':
        # The residues read the SAME proj(tau) the imaginary-axis term did,
        # through cosh instead of cos; the backend keeps it alive.
        real_screening = LaplaceRealScreening(proj_tau, grid, eps, nocc,
                                              pair_energies=pairs)
    del proj_tau
    roots, pole_strengths, records = _contour_roots(
        continuation, states, starts, admission, Bps, wcs, eps, nocc, nu,
        nu_weights, xc_correction, n_poles, sop_stride,
        real_screening, pair_energies=pairs)
    if after:
        roots = add_reaction_field(np.asarray(roots, float), reaction_field,
                                   states, spin if unrestricted else None)

    diagnostics = {'continuation': continuation, 'ntau': int(ntau),
                   'nfreq_cd': int(nfreq), 'w0_cd': float(w0),
                   # the residue treatment that RAN: 'cd' asks the
                   # explicit backend, the other two are their own
                   'residue_route_taken': ('explicit' if continuation == 'cd'
                                           else continuation),
                   'states': records}
    return roots * HARTREE_TO_EV, pole_strengths, diagnostics
