"""The mean-field skeleton derivatives of a nuclear gradient in fixed tiles
over the ranks: the fitted Fock skeleton by auxiliary tiles, the interpolated
exchange skeleton by the row fit's grid-row tiles.

A correlated force on a fitted or interpolated mean field
needs the skeleton (coefficients held fixed) of three two-electron terms: the
folded Fock partial Tr[g F] of the relaxed density, the Sigma_x - v_xc
correction of the quasiparticle energies, and, on an ISDF-K reference, the
mean field's own exchange force. Formed whole, each holds (mu nu|P) and its
adjoint as (nao, nao, naux) arrays on every rank, and the interpolated one
(M, M) arrays and the whole fit's adjoint beside them, whatever the rank
count: nao^2 naux and M^2 doubles, hundreds of GB each on a system of a few
hundred atoms.

Fitted Fock skeleton. With (ab|cd) = sum_PQ J[ab,P] Vinv[P,Q] J[cd,Q] and
the folded density Gamma_abcd = g_ab D_cd - g_ac D_bd / 2 (D = Cd Cd^T), every
three-centre term reads the adjoint on J only symmetrized in its AO pair,
S = Jbar + Jbar^T:

    sum_{m n P} S[m,n,P] (grad_m m n|P) + (1/2) S[m,n,P] (m n|grad_P P)
    S_c = 2 (g (V^-1 b)_P + D (V^-1 a)_P),    a_P = g.J^P,  b_P = D.J^P
    S_x = -w (g Kt^P Cd^T + Cd Kt^P^T g),      Kt^P = sum_Q Vinv_PQ J^Q Cd

with the two-centre term of Vbar = -sym((V^-1 a)(V^-1 b)^T) + (w/2) Vinv T
Vinv, T_PQ = tr[g J^P D J^Q] (the Coulomb half, and the full-range exchange
at weight w). The auxiliary index is cut into fixed tiles of consecutive
shells (`SKELETON_AUX_TILE` functions), tile t rank t % size's, and inside a
tile the first AO index into slabs whose derivative block stays under
`THREE_CENTER_BLOCK_BYTES`: each (slab, tile) block of (mn|P), its two
derivative integrals and S_x is made, contracted and dropped. S_c is never
written out: a derivative block meets V^-1 a and V^-1 b, or g and D, in one
product, and what is left has two indices. With g = D in place of g the same
two products give the skeleton of the Coulomb energy Tr[D J[D]] / 2, so a
force that needs both takes both from one pass (`coulomb_energy`). Pass 1 gives a
tile's rows of a, b and L^P = J^P Cd; a and b are gathered verbatim and
solved on every rank (locked to rank 0's); for the exchange, L moves in one
exchange from the auxiliary tiles to fixed blocks of whole occupied orbitals
(`SKELETON_EXCHANGE_OCC_BLOCK`, a rank's blocks one contiguous run), where
Kt = V^-1 L is solved on the metric's Cholesky factor V = Lc Lc^T, At = Kt g
is formed and each block's (naux, naux) term of Vinv T Vinv =
<g Kt^P, Kt^Q> is taken; each term's rows go to their tile's owner in one
exchange and add there in block order, and At moves back to the tiles in a
second exchange. Neither V^-1 nor the product Vinv T Vinv is formed: on a near-singular metric (DMABN/aug-cc-pVDZ-JKFIT, smallest
eigenvalue 7e-8) they lose digits that the solves keep, about 1e-6 Ha/Bohr
of a force. Pass 2 is each tile's (natm, 3) addend: its AO-slab
contractions, its auxiliary centres and its rows of the two-centre
derivative. Every tile's (natm, 3) addend reaches every rank and is added in
tile order (`ordered_sum`), so the skeleton is the one-rank bits at every
rank count.

Interpolated exchange. E = -(p/4) sum_w w sum_PQ Z^w_PQ W1_PQ W2_PQ with
Z^w = M^T V_w M and W = X dm X^T. Every channel shares M, so the adjoints
collapse onto Vsum = sum_w w V_w and H = W1 o W2:

    MT_bar = -(p/2) (H M^T) Vsum,    V_bar^w = -(p w/4) M H M^T,
    X_bar  = -(p/2) [(Zs o W2) X dm + (Zs o W1) X dm_other],  Zs = M^T Vsum M

In the row fit's tiles (tile t rank t % size's) each column tile's owner
broadcasts [X_j | M^T_j | X_j dm | X_j dm_other] in tile order; every rank
forms the (tile, tile) blocks of W1, W2 and Zs for its row tiles and
accumulates A_i = sum_j H_ij M^T_j and X_bar_i; M H M^T = sum_i M^T_i^T A_i
reaches rank 0 tile by tile in tile order. `isdf_fit_adjoint.fit_rows_adjoint`
carries MT_bar and X_bar to the nuclei in the same tiles; `isdf_exchange_sweep`
stops before it, so a force contracts every skeleton's seeds with its own in
one `isdf_fit_adjoint.fit_rows_adjoints` call. The skeletons of one force
share more than that call: all are bilinear in densities one of which is the
SCF's, on few operators, so one sweep over the tile pairs makes the seeds of
all of them (`_SweepPlan`), those reported apart kept apart. Nothing is summed across ranks, so
the result is the same bits at every rank count, one rank included. The
estimator is the row fit's, the one the distributed ISDF-K SCF minimized; its
M^T and collocation tiles are reused when they are handed in. The AO-product
test set takes the same seeds on its own row fit and adjoint
(`ao_product_fit_rows`, `ao_product_fit_rows_adjoints`), so no rank holds an
(M, M) array there either.

XC skeleton on a moving grid. T = Tr[g v_xc[D]] = sum_k w_k f(r_k) with
f = sum_i v_i rho^g_i (v = de/drho_i; rho_i = rho, grad rho, tau) is the
g-directional derivative of E_xc[D], and the energy's Becke grid moves with
the atoms: each point r_k rides with its owner o(k), and its weight
w_k = vol_k P_o(r_k) / sum_b P_b(r_k) changes with every atom. So

    dT/dR_A = sum_k w_k d_A f(r_k)|_grid fixed          (the AOs move)
            + sum_{k: o(k)=A} w_k grad_r f(r_k)          (the points move)
            + sum_k (dw_k/dR_A) f(r_k)                   (the weights move)

where d_A f needs the kernel, u_j = sum_i f_ij rho^g_i, for the density's
response. The AO translation identity grad_r f = -sum_B d_B f turns the
second line into minus the first line's atom sum over the owner's points, so
the three terms together sum to zero over atoms, point by point. The weights'
derivative is Becke's cell function differentiated as Johnson, Gill and
Pople (J. Chem. Phys. 98, 5612 (1993), appendix B) with every pair's three
moving centres, contracted with w_k f_k without forming dw/dR. The mean
field's own sorted grid is cut into fixed runs of `XC_SKELETON_TILE` points,
tile t rank t % size's; each gives one (natm, 3) addend, the addends are
gathered verbatim and summed in tile order on every rank, so the result is
the same bits at every rank count, one rank included. A rank takes a run of
its tiles at a time, one for each of its threads (`_XCGridPass`): pyscf's
kernels run tile after tile on the main thread, each on its own OpenMP pool,
and the NumPy work between and after them is dealt over the threads, one tile
on one thread, so a tile's addend takes the same operations in a run of any
length.

The mean field's own force. At fixed D the energy of a `j_route='df-direct'`
SCF differentiates term by term, each in fixed tiles gathered verbatim
(`tile_sum`): Tr[D dh] - Tr[W dS] by atoms, E_J = Tr[D J[D]] / 2 as the
Coulomb half of the fitted skeleton at g = D by auxiliary tiles, and E_xc on
the moving grid by grid tiles, the three terms above with f = e_xc and v in
place of the kernel (the energy is first order in rho). A density-fitted
SCF's exact exchange is the same skeleton's exchange half at g = D, one
`FittedFockSkeleton` per operator: the bare one, and a range-separated
hybrid's erf(omega r)/r on its own attenuated fit, whose singular metric is
solved on the eigenvalue pseudo-inverse as pyscf's own gradient solves it
(`fitted_energy_skeleton`).
"""
import ctypes
from typing import NamedTuple

import numpy as np
import scipy.linalg
from pyscf import gto, lib
from pyscf.dft import gen_grid, numint, radi
from pyscf.scf import _vhf

from src.Base.factorization.test_sets import row_fit
from src.Base.numerics.constants import (ISDF_DUCHEMIN_BLASE, MB_PER_GB,
                                         SKELETON_AUX_TILE,
                                         SKELETON_EXCHANGE_OCC_BLOCK,
                                         SKELETON_EXCHANGE_TILE,
                                         THREE_CENTER_BLOCK_BYTES, XC_SKELETON_TILE)
from src.Base.factorization.separable_ri import (Held, row_layout, tile_collocation,
                                                 tile_edge)
from src.Base.factorization.distributed_df import rank0_metric_factor
from src.Base.factorization.ao_product_fit import three_centre_block
from src.Base.factorization.shell_runs import function_atoms, functions_to_atoms, shell_runs
from src.gradients.isdf_adjoint_pieces import two_centre_rows
from src.gradients.one_electron import one_electron_skeleton
from src.gradients.ao_product_fit_adjoint import row_fit_adjoints
from src.gradients.isdf_fit_adjoint import (AdjointSeeds, tiles_at_root,
                                            two_centre_rows_adjoint)
from src.Base.utils.parallel.mpi_grid import (allgather_ranges, broadcast_rows, claimed,
                                              contiguous_block, current_comm,
                                              exchange_blocks, lockstep,
                                              exchange_rows, ordered_sum,
                                              partition)
from src.Base.utils.parallel.memory import fits, left_mb
from src.Base.utils.parallel.threads import (blas_single_threaded,
                                             openmp_threads, row_map)


class FittedFockSkeleton:
    """The fitted Fock skeleton of one folded partial g over auxiliary tiles.

    `prepare(tiles, comm)` runs pass 1 on the tiles this rank owns and the
    collectives after it; `addend(t)` is then tile t's (natm, 3), the same
    bits whichever rank computes it. `fitted_fock_skeleton` is the sum.

    g_ao, dm: the folded partial and the SCF density, AO basis, symmetric.
    occ: Cd with dm = Cd Cd^T, needed only for the exchange.
    coulomb: whether the Coulomb half is taken; exchange: the summed weight
    of the exchange channels of operator `omega` (0 for none).
    coulomb_energy: whether an addend carries, beside its share of Tr[g F],
    that of the Coulomb energy Tr[dm J[dm]] / 2, read off the same integrals:
    (2, natm, 3) in place of (natm, 3). Needs `coulomb`.
    omega: the operator, 0 the bare Coulomb one and a nonzero value the
    erf(omega r)/r of a range-separated hybrid, on the three- and
    two-centre integrals alike (pyscf's `range_coulomb` fit).

    The metric is solved as pyscf's density-fitted gradient solves it
    (`pyscf/df/grad/rhf.py::_gen_metric_solver`): through its Cholesky
    factor, and where that factorization fails -- an attenuated metric is
    singular -- through the pseudo-inverse of its eigenvalues above
    LINEAR_DEP_THR (`metric` says which, rank 0's choice on every rank).
    The pseudo-inverse is applied as its two factors
    (`distributed_df.metric_factor`'s eigen-replacement) and never formed: its entries reach 1/LINEAR_DEP_THR, and a product
    with it turns a last-bit change of the density into ~1e-8 Ha/Bohr of
    the force.
    """

    def __init__(self, mol, auxmol, g_ao, dm, occ=None, coulomb=True,
                 exchange=0.0, tile=None, max_bytes=THREE_CENTER_BLOCK_BYTES,
                 omega=0.0, coulomb_energy=False):
        self.omega = float(omega)
        if self.omega:
            # private copies: the attenuation lives in the molecules' env
            mol, auxmol = mol.copy(), auxmol.copy()
            mol.omega = auxmol.omega = self.omega
        self.mol, self.auxmol = mol, auxmol
        self.metric = None
        self.g = np.ascontiguousarray(g_ao, dtype=float)
        self.D = np.ascontiguousarray(dm, dtype=float)
        self.coulomb, self.w = bool(coulomb), float(exchange)
        self.coulomb_energy = bool(coulomb_energy)
        if self.coulomb_energy and not self.coulomb:
            raise ValueError('the Coulomb energy\'s skeleton rides the Coulomb '
                             'half: coulomb_energy needs coulomb')
        if self.w != 0.0 and occ is None:
            raise ValueError('the exchange half needs the occupied factor Cd '
                             'of the density, dm = Cd Cd^T')
        self.Cdt = (None if occ is None
                    else np.ascontiguousarray(np.asarray(occ, float).T))
        self.max_bytes = int(max_bytes)
        self.tiles = shell_runs(auxmol.ao_loc_nr(),
                                SKELETON_AUX_TILE if tile is None else tile)
        self.aux_loc = auxmol.ao_loc_nr()
        self.ao_loc = mol.ao_loc_nr()
        self.aux_atom = function_atoms(auxmol)
        self.Va = self.Vb = None
        self.At, self.VTV = {}, {}
        #: {array: most bytes of it this rank held at once}
        self.held = {}

    def _hold(self, name, nbytes):
        self.held[name] = max(self.held.get(name, 0), int(nbytes))

    def functions(self, t):
        """[p0, p1) of tile t's auxiliary functions."""
        k0, k1 = self.tiles[t]
        return int(self.aux_loc[k0]), int(self.aux_loc[k1])

    def slabs(self, t, comp):
        """AO shell slabs of tile t's `comp`-component block under the cap."""
        p0, p1 = self.functions(t)
        per_ao = comp * self.mol.nao_nr() * (p1 - p0) * 8
        return shell_runs(self.ao_loc, self.max_bytes // int(per_ao))

    def _block(self, intor, comp, s0, s1, t):
        """(comp, a, nao, n_t) of `intor` on AO shells [s0, s1) and tile t."""
        run = (s0, s1, int(self.ao_loc[s0]), int(self.ao_loc[s1]))
        out = three_centre_block(self.mol, self.auxmol, run, intor, comp,
                                 aux_shells=self.tiles[t])
        self._hold('integral_block', out.nbytes)
        return out.reshape(comp, run[3] - run[2], self.mol.nao_nr(), -1)

    def prepare(self, owned, comm=None, numerics=None):
        """Pass 1 on the `owned` tiles, then the gathers, the metric solves
        and the exchange's column blocks: every rank calls it,
        collectively. numerics: the run's Numerics, whose layout decides how
        the ranks solve the metric's factor (`rank0_metric_factor`; None: its
        defaults)."""
        rank, size = ((0, 1) if comm is None
                      else (comm.Get_rank(), comm.Get_size()))
        owners = [[int(t) for t in partition(len(self.tiles), r, size)]
                  for r in range(size)]
        nao, naux = self.mol.nao_nr(), self.auxmol.nao_nr()
        a, b = np.zeros(naux), np.zeros(naux)
        L = {}
        nocc = 0 if self.Cdt is None else self.Cdt.shape[0]
        for t in owned:
            p0, p1 = self.functions(t)
            if self.w:
                L[t] = np.empty((p1 - p0, nocc, nao))
            for s0, s1 in self.slabs(t, 1):
                a0, a1 = int(self.ao_loc[s0]), int(self.ao_loc[s1])
                JT = self._block('int3c2e', 1, s0, s1, t)[0].transpose(2, 1, 0)
                if self.coulomb:
                    flat = JT.reshape(p1 - p0, -1)
                    a[p0:p1] += flat @ np.ascontiguousarray(
                        self.g[:, a0:a1]).ravel()
                    b[p0:p1] += flat @ np.ascontiguousarray(
                        self.D[:, a0:a1]).ravel()
                if self.w:
                    # L^P as (nocc, nao) = (J^P Cd)^T, the slab's columns
                    L[t][:, :, a0:a1] = np.matmul(self.Cdt, JT)
                del JT
        self._hold('L_tiles', sum(x.nbytes for x in L.values()))
        ranges = [[self.functions(t) for t in own] for own in owners]
        V = self.auxmol.intor('int2c2e', aosym='s1')
        # the metric factor rule (`rank0_metric_factor`, rank 0's choice
        # on every rank): the Cholesky factor Lc where it exists, else the
        # eigen-replacement Xe, whose rows are the eigenvectors above
        # LINEAR_DEP_THR over the square roots of their eigenvalues, the
        # pseudo-inverse Xe^T Xe applied as its two factors and never formed.
        # The bare Coulomb half alone solves V directly and needs neither.
        Lc = Xe = None
        if self.w or self.omega:
            low, mode = rank0_metric_factor(self.mol, self.auxmol, comm, V,
                                            numerics=numerics)
            Lc, Xe = (low, None) if mode == 'cd' else (None, low)
        self.metric = 'eigen' if Xe is not None else 'cholesky'
        if self.coulomb:
            allgather_ranges(a, ranges, comm)
            allgather_ranges(b, ranges, comm)
            # each rank's own solve, rank 0's the one every addend reads
            self.Va, self.Vb = lockstep(
                (np.linalg.solve(V, a), np.linalg.solve(V, b)) if Xe is None
                else (Xe.T @ (Xe @ a), Xe.T @ (Xe @ b)), comm,
                check=True)
        if not self.w:
            return self
        del V
        # Kt = V^-1 L acts on each column of L alone, and At^P = Kt^P g mixes
        # the columns of one occupied orbital only, so the solve runs on
        # fixed blocks of whole occupied orbitals (`occupied_column_blocks`),
        # a rank's blocks one contiguous run: one exchange moves L from the
        # auxiliary tiles to the blocks, each block is solved, multiplied by
        # g and contracted into its (naux, naux) term of <g Kt^P, Kt^Q> on
        # its own, each term's rows add in block order on their tile's owner
        # (`_tile_rows_sum`), and one exchange moves At back to the tiles.
        # Each byte of L and At crosses once, where a stream of every tile to
        # every rank moved the whole tensor to each rank three times. Every
        # block is the same arithmetic on whichever rank holds it, so the
        # skeleton is the same bits at every rank count.
        blocks = occupied_column_blocks(nocc)
        runs = [contiguous_block(len(blocks), r, size) for r in range(size)]
        cols = [(blocks[b0][0], blocks[b1 - 1][1]) if b1 > b0 else (0, 0)
                for b0, b1 in runs]
        rows = [[self.functions(t) for t in own] for own in owners]
        nrows = [sum(p1 - p0 for p0, p1 in own) for own in rows]
        i0, i1 = cols[rank]
        mine = i1 - i0
        # tiles to blocks: this rank's tiles' rows, each rank's columns
        stacked = (np.concatenate([L.pop(t) for t in owned]) if owned
                   else np.empty((0, nocc, nao)))
        got = exchange_blocks(
            [np.ascontiguousarray(stacked[:, c0:c1, :]).reshape(
                len(stacked), (c1 - c0) * nao) for c0, c1 in cols],
            [(nrows[r], mine * nao) for r in range(size)], comm)
        stacked = None
        Lb = np.empty((naux, mine, nao))
        for r in range(size):
            at = 0
            for p0, p1 in rows[r]:
                Lb[p0:p1] = got[r][at:at + p1 - p0].reshape(p1 - p0, mine, nao)
                at += p1 - p0
        got = None
        self._hold('L_columns', Lb.nbytes)
        At = np.empty_like(Lb)
        terms = {}
        for b in range(*runs[rank]):
            b0, b1 = blocks[b][0] - i0, blocks[b][1] - i0
            X = Lb[:, b0:b1, :].reshape(naux, -1)
            if Xe is None:
                # V = Lc Lc^T, by substitution, never by an explicit inverse:
                # on a near-singular metric the inverse's product loses
                # digits that the solves keep
                Kb = scipy.linalg.solve_triangular(Lc, X, lower=True)
                Kb = scipy.linalg.solve_triangular(Lc, Kb, lower=True, trans='T')
            else:
                # the pseudo-inverse as its factors, Xe^T (Xe L): the
                # explicit one carries round-off of 1/LINEAR_DEP_THR into
                # every direction of Kt
                Kb = Xe.T @ (Xe @ X)
            Kb = Kb.reshape(naux, b1 - b0, nao)
            # (g Kt^P), the only form of Kt pass 2 reads
            At[:, b0:b1, :] = np.matmul(Kb, self.g)
            terms[b] = (At[:, b0:b1, :].reshape(naux, -1)
                        @ Kb.reshape(naux, -1).T)
            del Kb, X
        Lb = None
        self._hold('VTV_terms', sum(x.nbytes for x in terms.values()))
        # Vinv T Vinv = <g Kt^P, Kt^Q>: the product of the inverses would lose
        # digits as the square of the metric's condition number. A tile reads
        # only its own rows of it, so each block's term sends every rank its
        # tiles' rows in one exchange, and each rank adds the blocks' rows in
        # block order onto zeros: the same additions, element by element, as
        # the whole sum, without a chain through every rank or a broadcast.
        VTV = self._tile_rows_sum(terms, runs, rows, nrows, comm)
        terms = None
        at = 0
        for t in owned:
            p0, p1 = self.functions(t)
            self.VTV[t] = np.ascontiguousarray(VTV[at:at + p1 - p0])
            at += p1 - p0
        VTV = None
        # blocks back to tiles: each rank's tiles' rows of every rank's columns
        back = exchange_blocks(
            [np.ascontiguousarray(np.concatenate(
                [At[p0:p1] for p0, p1 in rows[r]]) if rows[r]
                else np.empty((0, mine, nao))).reshape(nrows[r], mine * nao)
             for r in range(size)],
            [(nrows[rank], (cols[r][1] - cols[r][0]) * nao) for r in range(size)],
            comm)
        At = None
        at = 0
        for t in owned:
            p0, p1 = self.functions(t)
            self.At[t] = np.empty((p1 - p0, nocc, nao))
            for r in range(size):
                c0, c1 = cols[r]
                self.At[t][:, c0:c1, :] = back[r][at:at + p1 - p0].reshape(
                    p1 - p0, c1 - c0, nao)
            at += p1 - p0
        back = None
        self._hold('At_tiles', sum(x.nbytes for x in self.At.values()))
        return self

    def _tile_rows_sum(self, terms, runs, rows, nrows, comm):
        """This rank's tiles' rows of the sum of the (naux, naux) block terms
        in block order: {b: term} of this rank's blocks (`runs[r]` rank r's
        consecutive blocks), `rows[r]` the row ranges of rank r's tiles and
        nrows[r] their count. Every term's rows go verbatim to their tile's
        owner in one `exchange_rows`, which adds them onto zeros in block
        order, so each element is the one-rank sum's."""
        size = 1 if comm is None else comm.Get_size()
        rank = 0 if comm is None else comm.Get_rank()
        naux = self.auxmol.nao_nr()
        mine = range(*runs[rank])
        send = np.empty((len(mine) * sum(nrows), naux))
        send_ranges, at = [], 0
        for r in range(size):
            start = at
            for b in mine:
                for p0, p1 in rows[r]:
                    send[at:at + p1 - p0] = terms[b][p0:p1]
                    at += p1 - p0
            send_ranges.append((start, at))
        nb = [b1 - b0 for b0, b1 in runs]
        recv = np.empty((sum(nb) * nrows[rank], naux))
        bounds = np.concatenate([[0], np.cumsum(nb)]) * nrows[rank]
        recv_ranges = [(int(bounds[r]), int(bounds[r + 1]))
                       for r in range(size)]
        self._hold('VTV_rows_moved', send.nbytes + recv.nbytes)
        exchange_rows(send, send_ranges, recv, recv_ranges, comm)
        send = None
        total = np.zeros((nrows[rank], naux))
        # the blocks of rank r follow those of rank r - 1: block order
        for k in range(sum(nb)):
            total += recv[k * nrows[rank]:(k + 1) * nrows[rank]]
        return total

    def _exchange_adjoint(self, t, a0, a1):
        """S_x[m, n, P] of tile t for m in [a0, a1), laid out [P, n, m]."""
        At = self.At[t]
        ST = np.matmul(At.transpose(0, 2, 1), self.Cdt[:, a0:a1])
        ST += np.matmul(self.Cdt.T, At[:, :, a0:a1])
        ST *= -self.w
        self._hold('exchange_adjoint', ST.nbytes)
        return ST

    def _coulomb_on_block(self, dT, t, a0, a1, on_ao):
        """The Coulomb half's contraction of one derivative block dT[P, n, m]
        of tile t, m in [a0, a1): per m (`on_ao`), sum_nP dT S_c, else per P,
        sum_nm dT S_c; (k, a1 - a0) or (k, n_t), k = 0 for Tr[g F] and, with
        `coulomb_energy`, k = 1 for the Coulomb energy. S_c[m, n, P] =
        2 (g_mn Vb_P + D_mn Va_P), the energy's 2 D_mn Vb_P, so the block meets
        two vectors and nothing of its size is made."""
        p0, p1 = self.functions(t)
        flat = dT.reshape(p1 - p0, -1)
        gD = np.stack([self.g[:, a0:a1], self.D[:, a0:a1]])     # [., n, m]
        Vb, Va = self.Vb[p0:p1], self.Va[p0:p1]
        if on_ao:
            on_b, on_a = (np.stack([Vb, Va]) @ flat).reshape(gD.shape)
            out = [np.einsum('nm,nm->m', on_b, gD[0])
                   + np.einsum('nm,nm->m', on_a, gD[1])]
            if self.coulomb_energy:
                out.append(np.einsum('nm,nm->m', on_b, gD[1]))
        else:
            of_g, of_D = (flat @ gD.reshape(2, -1).T).T
            out = [of_g * Vb + of_D * Va]
            if self.coulomb_energy:
                out.append(of_D * Vb)
        return 2.0 * np.stack(out)

    def _metric_rows(self, t):
        """Tile t's rows of the symmetric two-centre adjoint Vbar of
        Tr[g F]; the Coulomb energy's is -(1/2) Vb Vb^T."""
        p0, p1 = self.functions(t)
        rows = np.zeros((p1 - p0, self.auxmol.nao_nr()))
        if self.coulomb:
            rows -= 0.5 * (self.Va[p0:p1, None] * self.Vb[None, :]
                           + self.Vb[p0:p1, None] * self.Va[None, :])
        if self.w:
            rows += (0.5 * self.w) * self.VTV[t]
        return rows

    def addend(self, t):
        """(natm, 3): tile t's share of the skeleton, pass 2; with
        `coulomb_energy` (2, natm, 3), the Coulomb energy's share second."""
        mol, auxmol = self.mol, self.auxmol
        nao = mol.nao_nr()
        p0, p1 = self.functions(t)
        nsk = 2 if self.coulomb_energy else 1
        t_ao = np.zeros((nsk, 3, nao))
        t_aux = np.zeros((nsk, 3, p1 - p0))
        for s0, s1 in self.slabs(t, 3):
            a0, a1 = int(self.ao_loc[s0]), int(self.ao_loc[s1])
            ST = self._exchange_adjoint(t, a0, a1) if self.w else None
            d = self._block('int3c2e_ip1', 3, s0, s1, t)
            for x in range(3):
                # +(grad m n|P): the nuclear derivative carries the minus
                dT = d[x].transpose(2, 1, 0)
                if self.coulomb:
                    t_ao[:, x, a0:a1] -= self._coulomb_on_block(
                        dT, t, a0, a1, on_ao=True)
                if ST is not None:
                    t_ao[0, x, a0:a1] -= np.einsum('Pnm,Pnm->m', dT, ST)
            del d, dT
            d = self._block('int3c2e_ip2', 3, s0, s1, t)
            for x in range(3):
                dT = d[x].transpose(2, 1, 0)
                if self.coulomb:
                    t_aux[:, x] -= 0.5 * self._coulomb_on_block(
                        dT, t, a0, a1, on_ao=False)
                if ST is not None:
                    t_aux[0, x] -= 0.5 * np.einsum('Pnm,Pnm->P', dT, ST)
            del d, dT, ST
        t_aux[0] += two_centre_rows(auxmol, self._metric_rows(t), self.tiles[t])
        if self.coulomb_energy:
            t_aux[1] += two_centre_rows(
                auxmol, -0.5 * np.outer(self.Vb[p0:p1], self.Vb), self.tiles[t])
        out = []
        for on_ao, on_aux in zip(t_ao, t_aux):
            f = functions_to_atoms(on_ao, mol)
            np.add.at(f, self.aux_atom[p0:p1], on_aux.T)
            out.append(f)
        return np.stack(out) if self.coulomb_energy else out[0]


def occupied_column_blocks(nocc):
    """(i0, i1) blocks of SKELETON_EXCHANGE_OCC_BLOCK consecutive occupied
    orbitals: the column blocks of the fitted exchange skeleton's solve,
    fixed by nocc, never by the rank count."""
    w = SKELETON_EXCHANGE_OCC_BLOCK
    return [(i, min(i + w, int(nocc))) for i in range(0, int(nocc), w)]


def fitted_fock_skeleton(mol, auxmol, g_ao, dm, occ=None, coulomb=True,
                         exchange=0.0, comm=None, tile=None, numerics=None,
                         coulomb_energy=False):
    """(natm, 3) fitted skeleton of Tr[g F] (Coulomb half, full-range exchange
    at weight `exchange`), the same bits on every rank and at every rank
    count: a `FittedFockSkeleton` over this rank's tiles, its addends added
    in tile order (`ordered_sum`). numerics: the run's, which the metric's
    factor is solved on (`FittedFockSkeleton.prepare`). coulomb_energy: the
    pair (that skeleton, the (natm, 3) skeleton of the Coulomb energy
    Tr[dm J[dm]] / 2) instead, both from the one pass."""
    comm = current_comm() if comm is None else comm
    rank, size = ((0, 1) if comm is None
                  else (comm.Get_rank(), comm.Get_size()))
    if not coulomb and exchange == 0.0:
        return np.zeros((mol.natm, 3))
    if size > 1:
        g_ao, dm, occ = lockstep((g_ao, dm, occ), comm, check=True)
    skeleton = FittedFockSkeleton(mol, auxmol, g_ao, dm, occ=occ,
                                  coulomb=coulomb, exchange=exchange,
                                  tile=tile, coulomb_energy=coulomb_energy)
    mine = [int(t) for t in partition(len(skeleton.tiles), rank, size)]
    skeleton.prepare(mine, comm, numerics)
    # every tile's addend, added in tile order: the one-rank bits
    shape = (2, mol.natm, 3) if coulomb_energy else (mol.natm, 3)
    out = ordered_sum([(t, skeleton.addend(t)) for t in mine], comm,
                      onto=np.zeros(shape))
    return tuple(out) if coulomb_energy else out


def _derivative_exchange_screen(mol):
    """pyscf's prescreening of the derivative J/K (`pyscf.grad.rhf.get_jk`),
    built the same way, for a direct pass over a shell slice."""
    libcvhf = _vhf.libcvhf
    vhfopt = _vhf._VHFOpt(mol, 'int2e_ip1', 'CVHFgrad_jk_prescreen',
                          dmcondname='CVHFnr_dm_cond1')
    ao_loc = mol.ao_loc_nr()
    nbas = mol.nbas
    q_cond = np.empty((2, nbas, nbas))
    with mol.with_integral_screen(vhfopt.direct_scf_tol ** 2):
        for out, intor, cond in ((q_cond[0], 'int2e_ip1ip2', libcvhf.CVHFnr_int2e_pp_q_cond),
                                 (q_cond[1], 'int2e', libcvhf.CVHFnr_int2e_q_cond)):
            cond(getattr(libcvhf, mol._add_suffix(intor)), lib.c_null_ptr(),
                 out.ctypes, ao_loc.ctypes, mol._atm.ctypes, ctypes.c_int(mol.natm),
                 mol._bas.ctypes, ctypes.c_int(nbas), mol._env.ctypes)
    vhfopt.q_cond = q_cond
    return vhfopt


def derivative_exchange_rows(mol, dms, shells, vhfopt=None):
    """(ndm, 3, rows, nao): the K half of `pyscf.grad.rhf.get_jk`, signs
    included, for every density of `dms` in ONE direct pass over the
    four-centre derivative integrals, the rows of the AO shells
    [shells[0], shells[1]) only. The integrals and their screening are
    pyscf's; J is not formed. vhfopt: the screening of
    `_derivative_exchange_screen`, built once by a caller passing several
    slices."""
    sh0, sh1 = shells
    nbas = mol.nbas
    vk = _vhf.direct_mapdm(mol._add_suffix('int2e_ip1'), 's2kl', 'jk->s1il',
                           np.asarray(dms, float), 3, mol._atm, mol._bas, mol._env,
                           vhfopt=(_derivative_exchange_screen(mol) if vhfopt is None
                                   else vhfopt),
                           shls_slice=(sh0, sh1, 0, nbas, 0, nbas, 0, nbas))
    return -np.asarray(vk)


def exchange_skeleton_tiles(mol):
    """(s0, s1) runs of consecutive shells of at most SKELETON_EXCHANGE_TILE
    functions: the tiles of the exchange skeleton's derivative pass."""
    return shell_runs(mol.ao_loc_nr(), SKELETON_EXCHANGE_TILE)


def exchange_skeleton_tiled(mol, g_ao, D, omega, weight, comm=None):
    """(natm, 3) of weight * d/dR of one four-centre exchange channel
    (`mean_field_response.exchange_channel_skeleton`): both densities through
    one direct pass (`derivative_exchange_rows`) under the attenuation
    `omega`. The pass costs nao^4; its rows are cut into fixed shell tiles
    (`exchange_skeleton_tiles`), tile t rank t % size's over the ranks of
    `comm` (default `current_comm()`, every rank calling), so each rank's rows
    interleave the whole molecule and the ranks finish together (a screened
    row's cost differs between atoms far more than its AO count says); each
    tile gives a (natm, 3) addend, added in tile order (`tile_sum`): the same
    bits at every rank count. A tile's cost depends on the densities'
    screening as well as on its quartets, so the ranks claim the tiles as
    they finish (`mpi_grid.claimed`), the costliest by the Schwarz estimate
    first (`exchange_tile_costs`); which rank holds a tile does not touch the
    bits.
    """
    comm = current_comm() if comm is None else comm
    addend, ntiles, order = exchange_skeleton_pass(mol, g_ao, D, omega,
                                                   weight, comm)
    return tile_sum(addend, ntiles, mol.natm, comm, claims=order)


def exchange_skeleton_pass(mol, g_ao, D, omega, weight, comm=None):
    """(addend, ntiles, claims) of `exchange_skeleton_tiled`'s pass, for
    `tile_sum` or one pool of several passes (`tile_sums`): addend(t) the
    (natm, 3) of tile t, and the order its tiles are claimed in over more
    than one rank of `comm`, the costliest by the Schwarz estimate first
    (None on one rank)."""
    comm = current_comm() if comm is None else comm
    tiles = exchange_skeleton_tiles(mol)
    size = 1 if comm is None else comm.Get_size()
    screen = order = None
    if size > 1:
        with mol.with_range_coulomb(omega):
            screen = _derivative_exchange_screen(mol)
        costs = exchange_tile_costs(mol, tiles, screen)
        order = sorted(range(len(tiles)), key=lambda t: (-costs[t], t))
    ao_loc = mol.ao_loc_nr()
    ao_atom = function_atoms(mol)
    held = {} if screen is None else {'screen': screen}

    def addend(t):
        sh0, sh1 = tiles[t]
        p0, p1 = int(ao_loc[sh0]), int(ao_loc[sh1])
        with mol.with_range_coulomb(omega):
            if 'screen' not in held:
                held['screen'] = _derivative_exchange_screen(mol)
            vk_D, vk_g = derivative_exchange_rows(mol, [D, g_ao], (sh0, sh1),
                                                  held['screen'])
        rows = -weight * (np.einsum('ac,xac->xa', g_ao[p0:p1], vk_D, optimize=True)
                          + np.einsum('ad,xad->xa', D[p0:p1], vk_g, optimize=True))
        out = np.zeros((mol.natm, 3))
        np.add.at(out, ao_atom[p0:p1], rows.T)
        return out

    return addend, len(tiles), order


def exchange_tile_costs(mol, tiles, screen):
    """The estimated cost of each tile (s0, s1) of the derivative exchange
    pass: the AO-weighted count of the shell quartets (ij|kl), i in the
    tile, whose Schwarz bound q_ij q_kl (`screen.q_cond`, pyscf's) passes
    its `direct_scf_tol`. A function of the molecule and basis alone, the
    same on every rank."""
    q = np.asarray(screen.q_cond[1])
    nao_sh = np.diff(mol.ao_loc_nr()).astype(float)
    # the bounds of every pair, ascending, with the AO weight of all pairs
    # at or above each
    order = np.argsort(q, axis=None)
    bound = q.ravel()[order]
    weight = np.outer(nao_sh, nao_sh).ravel()[order]
    above = np.cumsum(weight[::-1])[::-1]
    tol = float(screen.direct_scf_tol)
    out = []
    for s0, s1 in tiles:
        qij = q[s0:s1]
        cut = np.searchsorted(bound, tol / np.maximum(qij, np.finfo(float).tiny).ravel())
        tail = np.where(cut < bound.size, above[np.minimum(cut, bound.size - 1)], 0.0)
        out.append(float((np.outer(nao_sh[s0:s1], nao_sh).ravel() * tail).sum()))
    return out


def isdf_exchange_rows(mol, auxmol, coords, layout, dm, dm_other=None,
                       prefactor=1.0, channels=((0.0, 1.0),), mt=None, X=None,
                       block=None, numerics=None, comm=None,
                       test_set=ISDF_DUCHEMIN_BLASE):
    """(centre, points, held) of d/dR E_K^ISDF at fixed densities on the row
    fit: the (natm, 3) centre terms of every integral and collocation, and
    the (nk, 3) adjoint on the points for the point and frame chain.

    E_K = -(prefactor/4) sum_w w sum_PQ Z^w_PQ (X dm X^T)_PQ (X o X^T)_PQ,
    o = dm_other (dm when None), channels [(omega, w)]. mt, X: this rank's
    tiles of the row fit's M^T and of the collocation, {tile: rows}, the
    SCF's own where it holds them; None fits and collocates here. layout:
    the pair columns the fit screened (`separable_ri.screened_layout`), None
    on the AO-product test set (`test_set` 'ao_products', whose row fit and
    adjoint are `ao_product_fit_rows` and `ao_product_fit_rows_adjoints`).
    `isdf_exchange_seeds`, then the fit adjoint of its seeds alone.
    """
    comm = current_comm() if comm is None else comm
    seeds, two, held = isdf_exchange_seeds(
        mol, auxmol, coords, layout, dm, dm_other=dm_other,
        prefactor=prefactor, channels=channels, mt=mt, X=X, block=block,
        numerics=numerics, comm=comm, test_set=test_set)
    adjoint = row_fit_adjoints(test_set, mol, auxmol, coords, layout, [seeds],
                               numerics=numerics, comm=comm, block=block)[0]
    held.update({f'adjoint_{k}': v for k, v in adjoint.held.items()})
    centre = adjoint.fit_centre + adjoint.coll_centre + two
    return centre, adjoint.fit_points + adjoint.coll_points, held


class ExchangeRequest(NamedTuple):
    """One interpolated exchange skeleton at fixed densities: d/dR of
    E_K = -(prefactor/4) sum_w w sum_PQ Z^w_PQ (X dm X^T)_PQ (X o X^T)_PQ,
    o = dm_other (dm when None), channels [(omega, w)]."""

    dm: np.ndarray
    dm_other: np.ndarray = None
    prefactor: float = 1.0
    channels: tuple = ((0.0, 1.0),)


def isdf_exchange_seeds(mol, auxmol, coords, layout, dm, dm_other=None,
                        prefactor=1.0, channels=((0.0, 1.0),), mt=None,
                        X=None, block=None, numerics=None, comm=None,
                        test_set=ISDF_DUCHEMIN_BLASE):
    """(seeds, centre, held): what d/dR E_K^ISDF of `isdf_exchange_rows`
    hands the row fit's adjoint, `isdf_exchange_sweep` of one target of one
    request."""
    ((seeds, centre),), held = isdf_exchange_sweep(
        mol, auxmol, coords, layout,
        [[ExchangeRequest(dm, dm_other, prefactor, channels)]], mt=mt, X=X,
        block=block, numerics=numerics, comm=comm, test_set=test_set)
    return seeds, centre, held


def _operator_weights(channels):
    """{omega: summed weight} of exchange channels, omega ascending, the
    operators whose weights cancel left out."""
    total = {}
    for omega, weight in channels:
        total[float(omega)] = total.get(float(omega), 0.0) + float(weight)
    return {omega: total[omega] for omega in sorted(total) if total[omega]}


class _SweepPlan:
    """The products one sweep over the grid tile pairs makes for `targets`,
    lists of `ExchangeRequest`s, each target the sum of its requests.

    With Z = M^T V M and W_a = X P_a X^T a request is one scalar
    f sum_PQ Z_PQ (W_a)_PQ (W_b)_PQ, linear in each density. Three things are
    shared:
      * an interaction V = sum_w w V_w serves every request whose summed
        weights are proportional to its own, the ratio a factor of the
        request (a global hybrid's K and its Sigma_x - v_xc are both the bare
        operator);
      * the requests of one target on one interaction and one second density
        are one request, their first densities summed;
      * a density is multiplied out once, whichever targets read it.

    densities: the P_a; interactions: [(channels, {omega: w})], the first
    request's; scales: each target's common prefactor; products: per target
    {interaction: [(a, b, f)]}, the Hadamard products W_a o W_b its adjoint
    on M^T reads; sides: per target {a: [(interaction, b, f)]}, the products
    Z o W_b that meet X P_a in its adjoint on X (a density that stands on
    both sides of its request counts twice). One request alone is computed
    in the operations and the order written here, with every factor 1.
    """

    def __init__(self, targets):
        self.densities, self.interactions, self._keys = [], [], []
        self.scales, self.products, self.sides = [], [], []
        for target in targets:
            scale, terms = None, []
            for dm, other, prefactor, channels in target:
                i, ratio = self._interaction(channels)
                factor = float(prefactor) * ratio
                if scale is None:
                    scale, f = factor, 1.0
                else:
                    f = factor / scale
                for term in terms:
                    if (other is not None and term[0] == i
                            and term[2] is not None
                            and np.array_equal(term[2], other)):
                        # one more first density on this second one
                        term[1] = term[1] + f * dm
                        break
                else:
                    terms.append([i, dm if other is None or f == 1.0 else f * dm,
                                  other, f if other is None else 1.0])
            products, sides = {}, {}
            for i, first, other, f in terms:
                a = self._density(first)
                b = a if other is None else self._density(other)
                products.setdefault(i, []).append((a, b, f))
                if a == b:
                    sides.setdefault(a, []).append((i, a, 2.0 * f))
                else:
                    sides.setdefault(a, []).append((i, b, f))
                    sides.setdefault(b, []).append((i, a, f))
            self.scales.append(scale)
            self.products.append(products)
            self.sides.append(sides)

    def _interaction(self, channels):
        """(index, ratio): the interaction `channels` read and how many times
        its weights are the first request's on it."""
        weights = _operator_weights(channels)
        first = next(iter(weights.values()), 1.0)
        key = (tuple(weights), tuple(w / first for w in weights.values()))
        if key not in self._keys:
            self._keys.append(key)
            self.interactions.append((list(channels), weights))
            return len(self._keys) - 1, 1.0
        i = self._keys.index(key)
        return i, first / next(iter(self.interactions[i][1].values()), 1.0)

    def _density(self, dm):
        for a, known in enumerate(self.densities):
            if known is dm or np.array_equal(known, dm):
                return a
        self.densities.append(dm)
        return len(self.densities) - 1


def _hadamard_sum(parts):
    """sum f A o B over the (f, A, B) of `parts`, in their order."""
    out = None
    for f, a, b in parts:
        term = a * b
        if f != 1.0:
            term *= f
        if out is None:
            out = term
        else:
            out += term
    return out


def isdf_exchange_sweep(mol, auxmol, coords, layout, targets, mt=None, X=None,
                        block=None, numerics=None, comm=None,
                        test_set=ISDF_DUCHEMIN_BLASE):
    """([(seeds, centre)] of `targets`, held): what d/dR E_K^ISDF of each
    target, a list of `ExchangeRequest`s that are added, hands the row fit's
    adjoint -- `isdf_fit_adjoint.AdjointSeeds` with MT_bar and X_bar on this
    rank's tiles and the bare metric's V_bar on rank 0 -- and the (natm, 3)
    of the attenuated metrics, which reach the nuclei outside the fit. The
    fit adjoint is linear in the seeds, so a force gathering several of these
    contracts their sum once (`isdf_fit_adjoint.fit_rows_adjoints`).

    One pass over the grid tile pairs serves every request (`_SweepPlan`
    says which products are shared). mt, X, layout, test_set: as
    `isdf_exchange_rows`'; without `mt` the row fit of `test_set` is made
    here: `fit_rows` on `layout`, or the AO-product one
    (`ao_product_fit_rows`)."""
    comm = current_comm() if comm is None else comm
    rank, size = ((0, 1) if comm is None
                  else (comm.Get_rank(), comm.Get_size()))
    if size > 1:
        coords, targets = lockstep((coords, [[list(r) for r in target]
                                             for target in targets]), comm,
                                   check=True)
    # planned on rank 0's densities, so every rank makes the same products
    plan = _SweepPlan(targets)
    block = tile_edge(block)
    nao, naux, natm = mol.nao_nr(), auxmol.nao_nr(), mol.natm
    nk = len(coords)
    tiles, owners, _ = row_layout(nk, block, comm)
    mine = owners[rank]
    hold = held = Held()

    if mt is None:
        fit = row_fit(test_set, mol, auxmol, coords, numerics=numerics,
                      comm=comm, block=block, layout=layout)
        mt = fit.mt
        held.update({f'fit_{k}': v for k, v in fit.held.items()})
        del fit
    if X is None:
        X = {t: tile_collocation(mol, coords[slice(*tiles[t])])
             for t in mine}
    # one metric per operator, every channel sharing M
    metrics, V = {}, []
    for channels, _ in plan.interactions:
        Vsum = np.zeros((naux, naux))
        for omega, weight in channels:
            if weight == 0.0:
                continue
            if omega not in metrics:
                aux_w = auxmol
                if omega != 0.0:
                    # a copy carries the operator, the caller's molecule none
                    aux_w = auxmol.copy()
                    aux_w.omega = omega
                metrics[omega] = aux_w.intor('int2c2e', aosym='s1')
            Vsum += weight * metrics[omega]
        V.append(Vsum)
    del metrics
    ndm = len(plan.densities)
    #: (target, interaction) of every adjoint on M^T
    reads = [(k, i) for k, products in enumerate(plan.products)
             for i in products]
    Y = [{t: X[t] @ dm for t in mine} for dm in plan.densities]
    G = [{t: mt[t] @ Vsum for t in mine} for Vsum in V]
    A = {ki: {t: np.zeros((len(mt[t]), naux)) for t in mine} for ki in reads}
    Xb = [{t: np.zeros((len(mt[t]), nao)) for t in mine} for _ in targets]
    hold('row_tiles', sum(a.nbytes for d in (X, mt, *Y, *G, *A.values(), *Xb)
                          for a in d.values()))
    for j, (j0, j1) in enumerate(tiles):
        owner = j % size
        if rank == owner:
            buf = np.hstack([X[j], mt[j]] + [y[j] for y in Y])
        else:
            buf = np.empty((j1 - j0, (1 + ndm) * nao + naux))
        broadcast_rows(buf, owner, comm)
        hold('column_tile', buf.nbytes)
        X_j, MT_j = buf[:, :nao], buf[:, nao:nao + naux]
        Y_j = [buf[:, nao + naux + a * nao:nao + naux + (a + 1) * nao]
               for a in range(ndm)]
        for t in mine:
            W = [y[t] @ X_j.T for y in Y]
            Z = [g[t] @ MT_j.T for g in G]
            for k, i in reads:
                A[k, i][t] += _hadamard_sum(
                    (f, W[a], W[b]) for a, b, f in plan.products[k][i]) @ MT_j
            for k, sides in enumerate(plan.sides):
                for a, parts in sides.items():
                    Xb[k][t] += _hadamard_sum(
                        (f, Z[i], W[b]) for i, b, f in parts) @ Y_j[a]
            # and two at most in a sum of Hadamard products
            hold('tile_blocks', sum(b.nbytes for b in (*W, *Z)) + 2 * W[0].nbytes)
            del W, Z
        del buf
    del Y, G
    C = {ki: np.zeros((naux, naux)) if rank == 0 else None for ki in reads}
    for t, got in tiles_at_root([mt] + [A[ki] for ki in reads], tiles, rank,
                                size, comm, hold):
        if got is not None:
            for ki, rows in zip(reads, got[1:]):
                C[ki] += got[0].T @ rows
    out = []
    for k, scale in enumerate(plan.scales):
        MTb = {}
        for t in mine:
            for i in plan.products[k]:
                part = A[k, i].pop(t) @ V[i]
                MTb[t] = part if t not in MTb else MTb[t] + part
            MTb[t] *= -0.5 * scale
            Xb[k][t] *= -0.5 * scale
        # {omega: this target's adjoint on the operator's metric}
        on_metric = {}
        for i in plan.products[k]:
            for omega, weight in plan.interactions[i][1].items():
                part = (None if rank != 0
                        else (-0.25 * scale * weight) * C[k, i])
                on_metric[omega] = (part if on_metric.get(omega) is None
                                    else on_metric[omega] + part)
        metric_bar = on_metric.pop(0.0, None)
        two = np.zeros(natm * 3)
        for omega, V_bar in on_metric.items():
            two += two_centre_rows_adjoint(auxmol, V_bar, block, rank, size,
                                           comm, hold, omega=omega)
        out.append((AdjointSeeds(mt_bar=MTb, x_bar_ao=Xb[k],
                                 metric_bar=metric_bar),
                    two.reshape(natm, 3)))
    return out, dict(held)


def xc_grid_tiles(npoints, tile=None):
    """[start, stop) runs of a grid's points in its own order,
    `XC_SKELETON_TILE` each: fixed by the grid, never by the rank count."""
    tile = XC_SKELETON_TILE if tile is None else int(tile)
    return [(p0, min(p0 + tile, npoints)) for p0 in range(0, npoints, tile)]


def becke_adjustment(mol, grids):
    """(natm, natm) a_ij of the grid's cell coordinate nu = mu + a_ij (1 - mu^2)
    (Becke's size adjustment, a = 0 without one), refusing a partition whose
    weights are not Becke's original cell function of that nu."""
    if grids.becke_scheme is not gen_grid.original_becke:
        raise NotImplementedError(
            f'the xc skeleton differentiates the original Becke partition, '
            f'not {grids.becke_scheme!r}')
    adjust = grids.radii_adjust
    if not callable(adjust) or grids.atomic_radii is None:
        return np.zeros((mol.natm, mol.natm))
    if adjust not in (radi.treutler_atomic_radii_adjust,
                      radi.becke_atomic_radii_adjust):
        raise NotImplementedError(
            f'the xc skeleton knows the Treutler and Becke radii adjustments, '
            f'not {adjust!r}')
    f = adjust(mol, grids.atomic_radii)
    # g + a (1 - g^2) at g = 0 is a, the table get_partition hands its C kernel
    return np.array([[f(i, j, 0.0) for j in range(mol.natm)]
                     for i in range(mol.natm)])


def becke_weight_response(mol, coords, owner, phi, adjust):
    """(natm, 3) of sum_k phi_k d ln w_k / dR for the Becke weights of points
    `coords`, point k riding with atom owner[k]; phi_k = w_k f_k gives
    sum_k f_k dw_k/dR.

    ln w = ln P_o - ln sum_b P_b with P_i = prod_{j != i} s(nu_ij), so
    d ln w = sum_{i>j} [lam_ij - (P_i pt_ij + P_j pt_ji) / Z] d mu_ij, where
    pt_ij = d ln s(nu_ij) / d mu_ij, pt_ji = d ln s(nu_ji) / d mu_ij and lam
    keeps the owner's own pairs. mu_ij = (r_i - r_j) / R_ij moves with atom i,
    atom j and the point: (u_i - mu e_ij) / R_ij, -(u_j - mu e_ij) / R_ij and
    (u_j - u_i) / R_ij, with u_a the unit vector from the point to atom a and
    e_ij that from j to i.
    """
    natm, n = mol.natm, len(coords)
    grad = np.zeros((natm, 3))
    if natm == 1 or n == 0:
        return grad
    R = mol.atom_coords()
    Rab = gto.inter_distance(mol)
    to_atom = R[:, None, :] - coords[None, :, :]
    dist = np.sqrt(np.einsum('akx,akx->ak', to_atom, to_atom))
    unit = to_atom / dist[:, :, None]

    def cells(i):
        mu = (dist[i] - dist[:i]) / Rab[i, :i, None]
        nu = mu + adjust[i, :i, None] * (1.0 - mu * mu)
        p1 = 0.5 * (3.0 - nu * nu) * nu
        p2 = 0.5 * (3.0 - p1 * p1) * p1
        p3 = 0.5 * (3.0 - p2 * p2) * p2
        return mu, nu, p1, p2, p3

    P = np.ones((natm, n))
    for i in range(1, natm):
        p3 = cells(i)[4]
        P[i] *= np.prod(0.5 * (1.0 - p3), axis=0)
        P[:i] *= 0.5 * (1.0 + p3)
    Z = P.sum(axis=0)
    at_point = np.zeros((3, n))
    for i in range(1, natm):
        mu, nu, p1, p2, p3 = cells(i)
        # ds/dnu dnu/dmu of the three-fold iterated cell function
        t = ((27.0 / 16.0) * (1.0 - p2 * p2) * (1.0 - p1 * p1)
             * (1.0 - nu * nu) * (1.0 - 2.0 * adjust[i, :i, None] * mu))
        s_ij, s_ji = 0.5 * (1.0 - p3), 0.5 * (1.0 + p3)
        # where a cell function vanishes so does t: nothing to divide
        pt_ij = -t / np.where(s_ij > 0.0, s_ij, 1.0)
        pt_ji = t / np.where(s_ji > 0.0, s_ji, 1.0)
        lam = ((owner == i) * pt_ij
               + (owner[None, :] == np.arange(i)[:, None]) * pt_ji)
        eta = lam - (P[i] * pt_ij + P[:i] * pt_ji) / Z
        psi = phi * eta / Rab[i, :i, None]
        e = (R[i] - R[:i]) / Rab[i, :i, None]
        s_mu = (psi * mu).sum(axis=1)
        s_uj = np.einsum('jk,jkx->jx', psi, unit[:i])
        grad[i] += psi.sum(axis=0) @ unit[i] - s_mu @ e
        grad[:i] += s_mu[:, None] * e - s_uj
        at_point += (np.einsum('jk,jkx->xk', psi, unit[:i])
                     - psi.sum(axis=0) * unit[i].T)
    np.add.at(grad, owner, at_point.T)
    return grad


class _XCTile:
    """One tile's points of the xc skeleton, whose (natm, 3) is the fixed-grid
    AO term, the points riding with their owners, and the weights' response
    (module docstring). g_ao None: of E_xc[dm] itself, f = e_xc and v in place
    of the kernel.

    Made in four steps, in this order: the constructor (the AO values and
    their products with the densities) and `kernel` (the functional) call
    pyscf, whose OpenMP pool they use, and belong to the calling thread;
    `densities` and `addend` are NumPy on this tile's own arrays, for any
    thread.
    """

    def __init__(self, mol, ni, xc_code, xctype, coords, weight, owner, g_ao,
                 dm, adjust, cutoff):
        self.mol, self.ni, self.xc_code = mol, ni, xc_code
        self.xctype, self.adjust = xctype, adjust
        real = owner >= 0
        self.coords, self.weight = coords[real], weight[real]
        self.owner = owner[real]
        if len(self.weight) == 0:
            return
        mask = gen_grid.make_mask(mol, self.coords)
        self.ao = ni.eval_ao(mol, self.coords,
                             deriv=1 if xctype == 'LDA' else 2,
                             non0tab=mask, cutoff=cutoff)
        shls, loc = (0, mol.nbas), mol.ao_loc_nr()
        ncomp = 1 if xctype == 'LDA' else 4
        self.cD, self.cg = (
            None if x is None
            else [numint._dot_ao_dm(mol, self.ao[i], x, mask, shls, loc)
                  for i in range(ncomp)]
            for x in (dm, g_ao))

    def _density(self, c):
        """rho_i of a symmetric AO matrix from its c_i = ao_i X (pyscf's
        'eff' layout: rho, grad rho, tau = |grad phi|^2 X / 2)."""
        ao = self.ao
        rows = [np.einsum('km,km->k', ao[0], c[0])]
        if self.xctype != 'LDA':
            rows += [2.0 * np.einsum('km,km->k', ao[i], c[0])
                     for i in (1, 2, 3)]
        if self.xctype == 'MGGA':
            rows.append(0.5 * sum(np.einsum('km,km->k', ao[i], c[i])
                                  for i in (1, 2, 3)))
        return np.array(rows)

    def densities(self):
        """rho_i of the density and of g_ao."""
        if len(self.weight) == 0:
            return
        self.rho = self._density(self.cD)
        self.rho_g = None if self.cg is None else self._density(self.cg)

    def kernel(self):
        """The functional's derivatives at the tile's points."""
        if len(self.weight) == 0:
            return
        rho_in = self.rho[0] if self.xctype == 'LDA' else self.rho
        self.exc, self.v, self.fxc = self.ni.eval_xc_eff(
            self.xc_code, rho_in, deriv=1 if self.cg is None else 2,
            xctype=self.xctype, spin=0)[:3]

    def addend(self):
        """The tile's (natm, 3)."""
        mol, weight, owner = self.mol, self.weight, self.owner
        out = np.zeros((mol.natm, 3))
        if len(weight) == 0:
            return out
        ao = self.ao
        cD, cg, rho, rho_g = self.cD, self.cg, self.rho, self.rho_g
        nvar, n = rho.shape
        v = np.reshape(self.v, (nvar, n))
        if cg is None:
            f = self.exc * rho[0]
            # the energy is first order in rho: v where T has its kernel
            wu, wv = weight * v, None
        else:
            fxc = np.reshape(self.fxc, (nvar, nvar, n))
            f = np.einsum('ik,ik->k', v, rho_g)
            # the density's response to the AOs moving goes through the kernel
            wu = weight * np.einsum('ijk,ik->jk', fxc, rho_g)
            wv = weight * v

        def mix(j, i):
            """wu_j c^D_i + wv_j c^g_i: one (coefficient, c) pair per density."""
            t = wu[j][:, None] * cD[i]
            if wv is not None:
                t += wv[j][:, None] * cg[i]
            return t

        # q_x[k, m] = w [v_0 d_x phi_m c_0 + v_i (d_x phi_m c_i + d_x d_i phi_m
        # c_0) + (v_tau / 2) d_x d_i phi_m c_i], one (v, c) pair per density:
        # (u, D) and (v, g); -2 sum_{k, m on B} q_x is the fixed-grid d/dR_B
        b = mix(0, 0)
        lean = []
        if self.xctype != 'LDA':
            for i in (1, 2, 3):
                b += mix(i, i)
                e_i = mix(i, 0)
                if self.xctype == 'MGGA':
                    e_i += 0.5 * mix(4, i)
                lean.append(e_i)
        # pyscf's deriv=2 AO rows of d_x d_i: xx xy xz yy yz zz from row 4
        hessian_rows = ((4, 5, 6), (5, 7, 8), (6, 8, 9))
        by_ao = np.zeros((3, mol.nao_nr()))
        by_point = np.zeros((3, len(weight)))
        for x in range(3):
            q = ao[1 + x] * b
            for i, e_i in enumerate(lean):
                q += ao[hessian_rows[x][i]] * e_i
            by_ao[x] = q.sum(axis=0)
            by_point[x] = q.sum(axis=1)
        out -= 2.0 * functions_to_atoms(by_ao, mol)
        # grad_r f = -sum_B d_B f at a point: the point term is +2 sum_m q_x
        np.add.at(out, owner, 2.0 * by_point.T)
        return out + becke_weight_response(mol, self.coords, owner, weight * f,
                                           self.adjust)


class _XCGridPass:
    """The addends of the xc grid skeleton's tiles, a run of them at a time.

    `tile(t)` starts tile t (`_XCTile`). `several(tiles)` is their (natm, 3)
    addends: the steps that call pyscf one tile after another on this thread,
    the NumPy steps dealt over the process's threads (`row_map`), the
    contraction with BLAS at one thread where `blas_single_threaded` holds it
    there (a smaller pool, or a simulated rank, keeps its count). A tile goes
    through one sequence of operations whatever the run, so its addend is
    `self(t)`'s. An exception in a thread reaches the
    caller once every thread is done, the first tile's if there are several.

    width: the tiles of a run, the same on every rank; they are all held at
    once (`xc_run_width`).
    """

    def __init__(self, tile, width):
        self.tile, self.width = tile, width

    def __call__(self, t):
        return self.several([t])[0]

    def several(self, tiles):
        held = [self.tile(t) for t in tiles]
        self._over_threads(lambda h: h.densities(), held)
        for h in held:
            h.kernel()
        with blas_single_threaded():
            return self._over_threads(lambda h: h.addend(), held)

    @staticmethod
    def _over_threads(step, held):
        raised = []

        def run(p, q):
            try:
                return [step(h) for h in held[p:q]]
            except Exception as error:
                raised.append((p, error))
                return []

        # no worker may still run when the caller moves the BLAS pool again:
        # finding the libraries while a second thread computes can deadlock
        parts = row_map(run, len(held), openmp_threads())
        if raised:
            raise min(raised, key=lambda r: r[0])[1]
        return [x for part in parts for x in part]


def xc_tile_bytes(mol, xctype, npoints, energy=False):
    """Bytes one tile of `npoints` points holds at its peak: the AO values and
    their products with the densities (one for the energy's own derivative,
    else two), six more arrays of their size in the contraction, and the cell
    functions' arrays, about 24 natm a point."""
    ao, c = (4, 1) if xctype == 'LDA' else (10, 4)
    per_point = ((ao + c * (1 if energy else 2) + 6) * mol.nao_nr()
                 + 24 * mol.natm)
    return 8 * per_point * npoints


def xc_run_width(mol, xctype, tiles, max_memory, energy=False, comm=None):
    """Tiles a rank takes at a time, the same number on every rank: one per
    thread, no more than an even share of them, and no more than fit what
    this process has not spent yet of max_memory (MB), the least over the
    ranks. At least one: a process at or over its max_memory goes tile after
    tile, so a max_memory left at pyscf's default of 4000 MB can leave threads
    idle. It moves no bits."""
    size = 1 if comm is None else comm.Get_size()
    if not tiles:
        return 1
    width = fits(left_mb(max_memory) / MB_PER_GB,
                 xc_tile_bytes(mol, xctype, tiles[0][1] - tiles[0][0], energy),
                 cap=min(openmp_threads(), -(-len(tiles) // size)))
    return width if size == 1 else min(comm.allgather(width))


def xc_grid_skeleton(mol, grids, ni, xc_code, g_ao, dm, comm=None,
                     tile=None, max_memory=None):
    """(natm, 3) of d/dR Tr[g_ao v_xc^DFT[dm]] with both AO matrices held and
    the Becke grid `grids` moving with the atoms, rank 0's on every rank
    (module docstring). Restricted densities; the functional part of
    `xc_code` only (exact exchange and a VV10 kernel are not here).
    max_memory: as `xc_grid_pass`'s."""
    return _xc_moving_grid(mol, grids, ni, xc_code, g_ao, dm, comm, tile,
                           max_memory)


def xc_energy_grid_skeleton(mol, grids, ni, xc_code, dm, comm=None,
                            tile=None, max_memory=None):
    """(natm, 3) of d/dR E_xc^DFT[dm] = d/dR sum_k w_k e_xc(r_k) with dm held
    and the Becke grid `grids` moving with the atoms, rank 0's on every rank:
    `xc_grid_skeleton`'s three terms with f = e_xc (module docstring)."""
    return _xc_moving_grid(mol, grids, ni, xc_code, None, dm, comm, tile,
                           max_memory)


def _xc_moving_grid(mol, grids, ni, xc_code, g_ao, dm, comm, tile,
                    max_memory):
    """The grid tiles, their addends and the verbatim gather of both xc
    skeletons; g_ao None is the energy's."""
    comm = current_comm() if comm is None else comm
    passed = xc_grid_pass(mol, grids, ni, xc_code, g_ao, dm, comm, tile,
                          max_memory)
    if passed is None:
        return np.zeros((mol.natm, 3))
    addend, ntiles, _ = passed
    return tile_sum(addend, ntiles, mol.natm, comm)


def xc_grid_pass(mol, grids, ni, xc_code, g_ao, dm, comm=None, tile=None,
                 max_memory=None):
    """(addend, ntiles, None) of the xc grid skeleton's pass (g_ao None:
    the energy's), for `tile_sum` or one pool of several passes
    (`tile_sums`), its tiles in tile order and evaluated in runs over the
    threads (`_XCGridPass`); None for a functional without a grid part.
    Collective over `comm` (the densities and grid locksteped
    to rank 0's), so every rank's addend of a tile is the same bits.
    max_memory: the process's budget (MB, pyscf's convention; default
    mol.max_memory). The tiles held at once fit what is left of it, and one
    is held where nothing is left (`xc_run_width`)."""
    comm = current_comm() if comm is None else comm
    size = 1 if comm is None else comm.Get_size()
    natm = mol.natm
    xctype = ni._xc_type(xc_code)
    if xctype == 'HF':
        return None
    if xctype not in ('LDA', 'GGA', 'MGGA'):
        raise NotImplementedError(f'the xc skeleton of a {xctype} functional')
    if grids.coords is None:
        grids.build()
    owner = getattr(grids, 'atm_idx', None)
    if owner is None:
        raise RuntimeError(
            "the grid does not record each point's atom (pyscf's "
            "Grids.atm_idx), which the points' motion needs")
    coords, weights = grids.coords, grids.weights
    if size > 1:
        g_ao, dm, coords, weights = lockstep((g_ao, dm, coords, weights),
                                             comm, check=True)
    adjust = becke_adjustment(mol, grids)
    tiles = xc_grid_tiles(len(weights), tile)

    def start(t):
        p0, p1 = tiles[t]
        return _XCTile(
            mol, ni, xc_code, xctype, coords[p0:p1], weights[p0:p1],
            owner[p0:p1], g_ao, dm, adjust, grids.cutoff)

    width = xc_run_width(mol, xctype, tiles,
                         mol.max_memory if max_memory is None else max_memory,
                         g_ao is None, comm)
    return _XCGridPass(start, width), len(tiles), None


def _run_width(addend):
    """Tiles `addend` evaluates at a time: `_XCGridPass.width`, 1 for a
    function of one tile."""
    return addend.width if isinstance(addend, _XCGridPass) else 1


def _fill(addends, addend, tiles):
    """Row t of `addends` = tile t's addend, for every t of the run `tiles`."""
    rows = (addend.several(tiles) if isinstance(addend, _XCGridPass)
            else [addend(t) for t in tiles])
    for t, row in zip(tiles, rows):
        addends[t] = row.ravel()


def tile_sum(addend, ntiles, natm, comm=None, claims=None):
    """(natm, 3) sum over tiles t of `addend(t)`, tile t rank t % size's,
    or with `claims` (an order of the tiles) whichever rank claims it first
    (`mpi_grid.claimed`): the addends are gathered verbatim and summed in
    tile order on every rank, so the same bits at every rank count and for
    any owners, ranks owning no tile included. An `_XCGridPass` without
    `claims` takes this rank's tiles in runs of its width."""
    comm = current_comm() if comm is None else comm
    rank, size = ((0, 1) if comm is None
                  else (comm.Get_rank(), comm.Get_size()))
    addends = np.zeros((ntiles, natm * 3))
    if claims is None or size == 1:
        mine = [t for t in range(ntiles) if t % size == rank]
        held = [[t for t in range(ntiles) if t % size == r] for r in range(size)]
        width = _run_width(addend)
        for k in range(0, len(mine), width):
            _fill(addends, addend, mine[k:k + width])
    else:
        mine = []
        for t in claimed(claims, comm):
            addends[t] = addend(int(t)).ravel()
            mine.append(int(t))
        held = [sorted(own) for own in comm.allgather(mine)]
    allgather_ranges(addends, [[(t, t + 1) for t in own] for own in held], comm)
    out = np.zeros(natm * 3)
    for row in addends:
        out += row
    return out.reshape(natm, 3)


def tile_sums(passes, natm, comm=None):
    """[(natm, 3)] of every pass of `passes`, [(addend, ntiles, claims)]
    as `tile_sum` takes them, its sum over its tiles, from ONE pool: over
    more than one rank every tile of every pass is claimed as ranks finish
    (`mpi_grid.claimed`), the passes in order, each pass's tiles in its
    `claims` order (tile order where None), so a rank done with the costly
    tiles of one pass goes on with the next pass's instead of waiting for
    the others. Each pass's addends are gathered verbatim and summed in its
    tile order on every rank: every sum is `tile_sum`'s bits (an addend's
    bits do not depend on the rank that runs it). A pass that evaluates runs
    of tiles (`_XCGridPass`, without `claims`) is claimed by runs, each named
    by its first tile; the claim itself is this thread's alone."""
    comm = current_comm() if comm is None else comm
    size = 1 if comm is None else comm.Get_size()
    passes = list(passes)
    addends = [np.zeros((ntiles, natm * 3)) for _, ntiles, _ in passes]
    widths = [_run_width(addend) if claims is None else 1
              for addend, _, claims in passes]
    order = [(p, int(t)) for p, (_, ntiles, claims) in enumerate(passes)
             for t in (range(0, ntiles, widths[p]) if claims is None
                       else claims)]
    mine = []
    for p, t in (order if size == 1 else claimed(order, comm)):
        addend, ntiles, _ = passes[p]
        tiles = list(range(t, min(t + widths[p], ntiles)))
        _fill(addends[p], addend, tiles)
        mine += [(p, k) for k in tiles]
    owned = [mine] if size == 1 else comm.allgather(mine)
    out = []
    for p, rows in enumerate(addends):
        held = [sorted(t for q, t in own if q == p) for own in owned]
        if size > 1:
            allgather_ranges(rows, [[(t, t + 1) for t in own] for own in held],
                             comm)
        total = np.zeros(natm * 3)
        for row in rows:
            total += row
        out.append(total.reshape(natm, 3))
    return out


def fitted_energy_skeleton(mol, auxmol, dm, occ=None, channels=(), comm=None,
                           tile=None, numerics=None):
    """(natm, 3) of d/dR (1/2) Tr[dm (J - (1/2) sum_w w K_omega)[dm]], the
    density-fitted Coulomb and exchange energy of a restricted SCF with dm
    held, rank 0's on every rank.

    channels: [(omega, w)] of the exchange (`exchange_channels`), each
    operator fitted on its own metric; occ: Cd with dm = Cd Cd^T, needed with
    any exchange. One `FittedFockSkeleton` at g = dm takes the Coulomb half
    and the bare channels' summed weight, one more each attenuated channel;
    their addends are summed over the auxiliary tiles by `tile_sum`.
    numerics: the run's, which each metric's factor is solved on.
    """
    comm = current_comm() if comm is None else comm
    rank, size = ((0, 1) if comm is None
                  else (comm.Get_rank(), comm.Get_size()))
    if size > 1:
        dm, occ = lockstep((dm, occ), comm, check=True)
    bare = sum(w for omega, w in channels if omega == 0.0)
    parts = [(0.0, True, bare)] + [(float(omega), False, float(w))
                                   for omega, w in channels
                                   if omega != 0.0 and w != 0.0]
    out = np.zeros((mol.natm, 3))
    for omega, coulomb, w in parts:
        skeleton = FittedFockSkeleton(mol, auxmol, dm, dm, occ=occ if w else None,
                                      coulomb=coulomb, exchange=w, tile=tile,
                                      omega=omega)
        skeleton.prepare([int(t) for t in partition(len(skeleton.tiles), rank,
                                                    size)], comm, numerics)
        # Tr[g F[dm]] at g = dm is twice the energy
        out += 0.5 * tile_sum(skeleton.addend, len(skeleton.tiles), mol.natm,
                              comm)
    return out


def one_electron_energy_skeleton(mol, hcore_deriv, dm, dme, comm=None):
    """(natm, 3) of Tr[dm dh/dR_A] - Tr[dme dS/dR_A], the atoms A over the
    ranks (`tile_sum`), rank 0's on every rank. hcore_deriv: pyscf's
    `hcore_generator` (kinetic, nuclear attraction, ECP); dme the
    energy-weighted density C n eps C^T."""
    comm = current_comm() if comm is None else comm
    if comm is not None and comm.Get_size() > 1:
        dm, dme = lockstep((dm, dme), comm, check=True)
    aoslices = mol.aoslice_by_atom()

    def addend(ia):
        s0, s1, p0, p1 = (int(x) for x in aoslices[ia])
        out = np.zeros((mol.natm, 3))
        out[ia] = np.einsum('xij,ij->x', hcore_deriv(ia), dm)
        # <d mu|nu> rows of the atom's own AOs, both slots by symmetry
        ds = mol.intor('int1e_ipovlp', comp=3,
                       shls_slice=(s0, s1, 0, mol.nbas))
        out[ia] += 2.0 * np.einsum('xij,ij->x', ds, dme[p0:p1])
        return out

    return tile_sum(addend, mol.natm, mol.natm, comm)


def one_electron_skeleton_split(mol, mf, gamma_ao_list, M_ao_list, comm=None):
    """`one_electron.one_electron_skeleton` with its atoms over the ranks of
    `comm` (default `current_comm()`, every rank calling): the densities are
    rank 0's (`lockstep`), rank r evaluates atoms r, r + size, ... and the
    atoms' rows are gathered verbatim, so every rank holds the one-rank
    skeleton of rank 0's densities, (len(targets), natm, 3)."""
    comm = current_comm() if comm is None else comm
    size = 1 if comm is None else comm.Get_size()
    if size == 1:
        return one_electron_skeleton(mol, mf, gamma_ao_list, M_ao_list)
    rank, natm, nk = comm.Get_rank(), mol.natm, len(gamma_ao_list)
    gamma_ao_list, M_ao_list = lockstep((list(gamma_ao_list), list(M_ao_list)),
                                        comm)
    out = one_electron_skeleton(mol, mf, gamma_ao_list, M_ao_list,
                                atoms=range(rank, natm, size))
    rows = np.ascontiguousarray(out.transpose(1, 0, 2).reshape(natm, nk * 3))
    allgather_ranges(rows, [[(a, a + 1) for a in range(r, natm, size)]
                            for r in range(size)], comm)
    return np.ascontiguousarray(rows.reshape(natm, nk, 3).transpose(1, 0, 2))
