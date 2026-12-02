"""The self-energy of the grid-subspace route in row form: the window
amplitudes and the linearized density, from the vectors' coefficients of the
subspace solution (`LinearResponse.space_time_subspace.SubspaceSpectrum`)
without any (ov, nroots) amplitude array.

With D = W^1/2 B the dressed three-index factors ([i, K, j], [i, K, a],
[a, K, b], in numerics.isdf.subspace.precision), R the Hartree rows,
xi and eta the coefficients of X and Y (zeta = xi + eta), rho = R zeta and
rho_d = W^-1/2 rho, the Casida route's amplitudes of root S, internal
orbital r and external orbital p are

    chi_a(S, r, p) = sum_K D^K_rp rho_d[K, S]                   (= sum_K B^K_rp rho[K, S])
    chi_b(S, r, p) = sum_P xi_PS T0[P, r, p] + eta_PS T1[P, r, p]

with the per-row vertex terms T0, T1 of the build intermediates of a grid
row P (`row_intermediates`):

    Ao[P, j, K] = sum_i Xo_Pi D^K_ij    Ev[P, K, a] = sum_i Xo_Pi D^K_ia
    Fo[P, j, K] = sum_a Xv_Pa D^K_ja    Cv[P, K, b] = sum_a Xv_Pa D^K_ab
    g1[P, K, p] = [Ao^T | Ev],  g2[P, K, p] = [Fo^T | Cv]
    r occupied:  T0 = g2_r . g1_p,  T1 = g1_r . g2_p
    r virtual:   T0 = g1_r . g2_p,  T1 = g2_r . g1_p

`window_amplitudes` forms both on the columns of a window U (external p ->
window vector w); `LaplaceDensity` sums the linearized density
-(G0 Sigma_c G0)(beta^-) of GW and GWGammaInf, whose residues are
R_pq = 2 [chi_a chi_a - (chi_b chi_a + chi_a chi_b)/4]_pq summed over roots
and internal orbitals with the pole denominators, every denominator by the
exponential sum of `Base.utils.grids.exponential_sum` (the oo and vv double poles
by the divided difference f_p f_q = (f_p - f_q)/(e_p - e_q)). Per node s and
internal r, with Gam[P, r, p] = sum_K D^K_rp Rp[K, P] (Rp = W^-1/2 R, so
chi_a = sum_P Gam zeta),

    K(s)[p, q] = sum_{P, r} eps_r(s) [(Gam - T0/2)[P, r, p] Q_xi(s)[P, r, q]
                                      + (Gam - T1/2)[P, r, p] Q_eta(s)[P, r, q]],
    Q_Y(s)[P, r, q] = sum_L A_Y(s)[L, P] D^L_rq,  A_Y(s) = rho_d Lambda(s) Y^T,

Lambda(s) = diag(e^{-Omega s}) and eps_r(s) = e^{(e_r - mu) s} (occupied r),
e^{-(e_r - mu) s} (virtual r). Q is linear in A, so Q_zeta = Q_xi + Q_eta is
never formed (GW: the T terms are absent and both factors are Gam). All nodes
and both Y go into one GEMM per internal orbital, (2 nl m, naux) (naux, n),
m the rows of a block. The work is n^4 (M nl naux n^2 for Q, the same for
K), one block of grid rows at a time (numerics.layout.tile_gb).

The density prints a progress line on rank 0 at most every DLIN_PROGRESS_S
seconds and, with a checkpoint prefix, writes every rank's partial K sums,
the next row block, its orbitals and the exponential-sum nodes to
`<prefix>.r<rank>.npz` at most every DLIN_CHECKPOINT_S seconds; a run that
finds them resumes there (`LaplaceDensity`).
"""
import hashlib
import os
import time

import numpy as np

from src.Base.numerics.constants import (CKPT_POLE_RTOL, DLIN_CHECKPOINT_S,
                                         DLIN_PROGRESS_S, SUBSPACE_FILE_GEOMETRY_TOL_BOHR)
from src.Base.orbital_spaces import gauge_rotation
from src.Base.utils.grids.exponential_sum import (exponential_sum,
                                                  exponential_sum_cancellation)
from src.Base.utils.linear_algebra.matrix_functions import eigh_sym, invsqrtm_sym
from src.Base.utils.parallel.mpi_grid import broadcast, current_comm
from src.SingleReference.LinearResponse.space_time import (layout_tile_gb,
                                                           square_tile_rows, tile_rows)
from src.SingleReference.LinearResponse.space_time_subspace import (PRECISION_DTYPES,
                                                                    dressed_factors)


class VertexFactors:
    """What the row form closes on: the dressed factors doo, dov, dvv
    ([i, K, j], [i, K, a], [a, K, b], in numerics.isdf.subspace.precision),
    W^-1/2, and from the subspace solution rho_d = W^-1/2 R zeta (naux, nroots)
    and Rp = W^-1/2 R (naux, M), with the vectors xo, xv and the coefficients
    xi, eta."""

    def __init__(self, coeff_df, w_aux, nocc, spectrum, numerics):
        self.dtype = PRECISION_DTYPES[numerics.isdf.subspace.precision]
        self.nocc, self.nmo, self.naux = nocc, coeff_df.shape[1], coeff_df.shape[0]
        self.doo, self.dov, self.dvv = dressed_factors(coeff_df, w_aux, nocc, self.dtype,
                                                       numerics)
        winv = invsqrtm_sym(w_aux, eigh_sym(w_aux))
        self.rp = winv @ spectrum.hartree
        self.rho_d = self.rp @ (spectrum.xi + spectrum.eta)
        self.xo, self.xv = spectrum.vectors.xo, spectrum.vectors.xv
        self.xi, self.eta, self.omega = spectrum.xi, spectrum.eta, spectrum.omega
        self.numerics = numerics

    def row_intermediates(self, p0, p1):
        """(Ao, Cv, Ev, Fo) of the grid rows [p0, p1) (module docstring), in
        the factors' precision: (m, o, K), (m, K, v), (m, K, v), (m, o, K)."""
        o, v, K = self.nocc, self.nmo - self.nocc, self.naux
        m = p1 - p0
        xo, xv = self.xo[p0:p1].astype(self.dtype), self.xv[p0:p1].astype(self.dtype)
        Ao = np.ascontiguousarray((xo @ self.doo.reshape(o, -1)).reshape(m, K, o)
                                  .transpose(0, 2, 1))
        Cv = (xv @ self.dvv.reshape(v, -1)).reshape(m, K, v)
        Ev = (xo @ self.dov.reshape(o, -1)).reshape(m, K, v)
        Fo = np.ascontiguousarray((self.dov.reshape(o * K, v) @ xv.T).reshape(o, K, m)
                                  .transpose(2, 0, 1))
        return Ao, Cv, Ev, Fo

    def row_blocks(self, row_bytes):
        """[(p0, p1)]: blocks of grid rows of row_bytes each in the layout's
        budget, at most ISDF_SQUARE_TILE_ROWS rows (`square_tile_rows`)."""
        M = self.xo.shape[0]
        rows = square_tile_rows(tile_rows(M, layout_tile_gb(self.numerics), row_bytes))
        return [(p0, min(p0 + rows, M)) for p0 in range(0, M, rows)]

    def dressed_rows(self, U):
        """W[K, r, w] = sum_p D^K_rp U_pw, (naux, nmo, nw), in double."""
        o = self.nocc
        uo, uv = U[:o].astype(self.dtype), U[o:].astype(self.dtype)
        W = np.empty((self.naux, self.nmo, U.shape[1]))
        for i in range(o):
            W[:, i] = self.doo[i] @ uo + self.dov[i] @ uv
        for a in range(self.nmo - o):
            W[:, o + a] = np.ascontiguousarray(self.dov[:, :, a]).T @ uo + self.dvv[a] @ uv
        return W


def window_amplitudes(factors, U, vertex):
    """(chi_a, chi_b), (nroots, nmo, nw) each: the amplitudes of every root and
    internal orbital on the window columns U (nmo, nw) (module docstring);
    chi_b None where `vertex` is False. One pass over blocks of grid rows."""
    o, n, K = factors.nocc, factors.nmo, factors.naux
    nw = U.shape[1]
    W = factors.dressed_rows(U)
    chi_a = (factors.rho_d.T @ W.reshape(K, -1)).reshape(-1, n, nw)
    if not vertex:
        return chi_a, None
    dt = factors.dtype
    wo = np.ascontiguousarray(W[:, :o].transpose(1, 0, 2)).astype(dt)      # (o, K, nw)
    wv = np.ascontiguousarray(W[:, o:].transpose(1, 0, 2)).astype(dt)      # (v, K, nw)
    chi_b = np.zeros_like(chi_a)
    item = np.dtype(dt).itemsize
    for p0, p1 in factors.row_blocks(item * 2 * K * n + 8 * 2 * n * nw):
        m = p1 - p0
        Ao, Cv, Ev, Fo = factors.row_intermediates(p0, p1)
        xo, xv = factors.xo[p0:p1].astype(dt), factors.xv[p0:p1].astype(dt)
        g1 = (xo @ wo.reshape(o, -1)).reshape(m, K, nw)    # sum_i Xo_Pi W[K, i, w]
        g2 = (xv @ wv.reshape(n - o, -1)).reshape(m, K, nw)
        T0 = np.empty((m, n, nw))
        T1 = np.empty((m, n, nw))
        T0[:, :o] = np.matmul(Fo, g1)
        T1[:, :o] = np.matmul(Ao, g2)
        T0[:, o:] = np.matmul(np.ascontiguousarray(Ev.transpose(0, 2, 1)), g2)
        T1[:, o:] = np.matmul(np.ascontiguousarray(Cv.transpose(0, 2, 1)), g1)
        chi_b += (factors.xi[p0:p1].T @ T0.reshape(m, -1)
                  + factors.eta[p0:p1].T @ T1.reshape(m, -1)).reshape(chi_b.shape)
    return chi_a, chi_b


def divided_exp(a, b, s):
    """(e^{a s} - e^{b s}) / (a - b) for the outer pairs of a, b (s e^{a s} where
    a = b), as e^{max s} (1 - e^{-|a - b| s}) / |a - b|: no overflow for
    a, b <= 0."""
    A, B = a[:, None], b[None, :]
    d = np.abs(A - B)
    hi = np.maximum(A, B)
    small = d < 1e-12
    val = np.exp(hi * s) * (-np.expm1(-d * s)) / np.where(small, 1.0, d)
    return np.where(small, s * np.exp(hi * s), val)


def _signed_permutation(u):
    """Whether u holds only 0 and +-1 (a snapped signed permutation)."""
    return bool(np.all((u == 0.0) | (np.abs(u) == 1.0)))


def _rotate(u_left, K, u_right):
    """u_left^T K[l] u_right for every node l; a snapped signed permutation is
    applied by indexing and sign, which rounds nothing."""
    if _signed_permutation(u_left) and _signed_permutation(u_right):
        il, jl = np.nonzero(u_left)           # u_left[p, a] = +-1: new a from old p
        ir, jr = np.nonzero(u_right)
        out = np.empty_like(K)
        out[:, jl[:, None], jr[None, :]] = (K[:, il[:, None], ir[None, :]]
                                             * u_left[il, jl][:, None]
                                             * u_right[ir, jr][None, :])
        return out
    return np.einsum('pa,lpq,qb->lab', u_left, K, u_right, optimize=True)


class LaplaceDensity:
    """The linearized density -(G0 Sigma_c G0)(beta^-) of GW (vertex False) or
    GWGammaInf (vertex True) on the subspace solution in `factors`, at
    orbital energies e (module docstring). `density()` returns the per-spin
    dD (nmo, nmo), occupation one per orbital, symmetric; `record` the nodes'
    count, range, error, cancellation and digest, and the resume.

    Nodes: the tabulated minimax sum on [xmin, xmax] = [e_LUMO - e_HOMO +
    Omega_min, e_max - e_min + Omega_max] of at least
    numerics.isdf.subspace.laplace_nodes nodes (`exponential_sum`), taken on
    rank 0 and broadcast, so every rank sums on the bits of one set.

    checkpoint: a path prefix, or None. Every rank writes its partial sums,
    the next row block, the orbitals `mo_coeff` and the nodes to
    `<checkpoint>.r<rank>.npz` at a row-block boundary at most every
    DLIN_CHECKPOINT_S seconds and when it is done. A run that finds its file
    resumes there: it uses the stored nodes (not the ones its own poles, equal
    only to roundoff, would scale the table to), and rotates the
    sums from the stored orbitals into its own by U = C_old^T S C
    (`orbital_spaces.gauge_rotation`, `overlap` the AO overlap; a rotation
    that mixes orbitals of different energies is refused). A file of another
    rank count, row count, row block, orbital count, node request, precision,
    vertex, pole set (CKPT_POLE_RTOL) or geometry (`coords`, Bohr,
    SUBSPACE_FILE_GEOMETRY_TOL_BOHR) is refused, and so are ranks that would
    resume at different blocks or with different nodes. A refusal or a failed
    node choice on any rank is raised on every rank (`together`), and rank 0 decides
    when the ranks save, so they save at the same block."""

    def __init__(self, factors, e, vertex, checkpoint=None, mo_coeff=None, overlap=None,
                 coords=None, comm=None):
        if checkpoint is not None and (mo_coeff is None or overlap is None or coords is None):
            raise ValueError('a checkpoint of the linearized density needs the '
                             'orbitals, the AO overlap and the atom coordinates of the run')
        self.f, self.vertex = factors, bool(vertex)
        comm = current_comm() if comm is None else comm
        self.comm = comm
        self.rank = 0 if comm is None else comm.Get_rank()
        size = 1 if comm is None else comm.Get_size()
        self.e = np.asarray(e, float)
        o, n, K = factors.nocc, factors.nmo, factors.naux
        om = factors.omega
        self.mu = 0.5 * (self.e[o - 1] + self.e[o])
        self.xmin = (self.e[o] - self.e[o - 1]) + om.min()
        self.xmax = (self.e.max() - self.e.min()) + om.max()
        item = np.dtype(factors.dtype).itemsize
        self.blocks = factors.row_blocks(item * 3 * K * n)
        rows = self.blocks[0][1] - self.blocks[0][0]
        nl_req = factors.numerics.isdf.subspace.laplace_nodes
        self.fingerprint = np.array([size, factors.xo.shape[0], rows, n, o, nl_req,
                                     om.size, item, int(self.vertex),
                                     om.sum(), om.min(), om.max()], float)
        self.mo_coeff, self.overlap = mo_coeff, overlap
        self.coords = None if coords is None else np.asarray(coords, float)
        self.path = None if checkpoint is None else f'{checkpoint}.r{self.rank}.npz'
        self.next_block = 0
        found = broadcast_all(self.path is not None and os.path.exists(self.path), comm)
        if any(found) and not all(found):
            raise ValueError(f'{checkpoint}: checkpoints of ranks {np.flatnonzero(found).tolist()} '
                             f'exist, of ranks {np.flatnonzero(np.logical_not(found)).tolist()} not')
        if all(found):
            together(self._resume, comm)
        else:
            chosen = together(lambda: (exponential_sum(self.xmin, self.xmax, nl_req)
                                    if self.rank == 0 else None), comm)
            self.s, self.w, self.error, self.cancel = broadcast(chosen, comm)
            nl = len(self.s)
            self.Ko = np.zeros((nl, n, n))          # internal r occupied: every (p, q)
            self.Kv = np.zeros((nl, o, n))          # internal r virtual: rows p occupied
            self.Kvo = np.zeros((nl, n - o, o))     # internal r virtual: (p virtual, q occupied)
        if len(set(broadcast_all(self.next_block, comm))) > 1:
            raise ValueError(f'{checkpoint}: the ranks hold checkpoints at different '
                             f'row blocks')
        if any(not np.array_equal(s, self.s)
               for s in broadcast_all(np.asarray(self.s), comm)):
            raise ValueError(f'{checkpoint}: the ranks hold different exponential-sum '
                             f'nodes')
        nl = len(self.s)
        # the chunk of internal orbitals from the final node count: another
        # chunking sums the blocks in another order
        self.chunk = max(1, int(layout_tile_gb(factors.numerics) * 1e9
                                / (item * (5 + 2 * nl) * rows * n)))
        digest = hashlib.sha1(np.ascontiguousarray(self.s, float).tobytes()
                              + np.ascontiguousarray(self.w, float).tobytes()).hexdigest()
        self.record = {'nodes': nl, 'x_range_ha': [float(self.xmin), float(self.xmax)],
                       'error': float(self.error), 'cancellation': float(self.cancel),
                       'nodes_sha1': digest[:16], 'row_blocks': len(self.blocks),
                       'resumed_at_block': int(self.next_block)}

    def _resume(self):
        """Read this rank's checkpoint (class docstring)."""
        with np.load(self.path) as f:
            ck = {k: f[k] for k in f.files}
        fp = ck['fingerprint']
        same = (fp.shape == self.fingerprint.shape
                and np.array_equal(fp[:9], self.fingerprint[:9])
                and np.allclose(fp[9:], self.fingerprint[9:], rtol=CKPT_POLE_RTOL, atol=0))
        if not same:
            raise ValueError(f'{self.path}: a checkpoint of another run (ranks, rows, row '
                             f'block, orbitals, nodes asked, precision, vertex or poles '
                             f'differ: {fp.tolist()} vs {self.fingerprint.tolist()})')
        if (ck['coords'].shape != self.coords.shape
                or np.abs(ck['coords'] - self.coords).max() > SUBSPACE_FILE_GEOMETRY_TOL_BOHR):
            raise ValueError(f'{self.path}: a checkpoint written at another geometry')
        o = self.f.nocc
        u_oo, u_vv = gauge_rotation(ck['mo_coeff'], self.mo_coeff, self.overlap, o,
                                    self.path, energies=self.e)
        n = self.f.nmo
        u = np.zeros((n, n))
        u[:o, :o], u[o:, o:] = u_oo, u_vv
        self.Ko = _rotate(u, ck['Ko'], u)
        self.Kv = _rotate(u_oo, ck['Kv'], u)
        self.Kvo = _rotate(u_vv, ck['Kvo'], u_oo)
        self.s, self.w = ck['s'], ck['w']
        self.error = float(ck['error'])
        self.cancel = exponential_sum_cancellation(self.s, self.w, self.xmin, self.xmax)
        self.next_block = int(ck['next_block'])

    def _save(self, k):
        """This rank's partial sums before row block k."""
        tmp = self.path + '.tmp.npz'
        np.savez(tmp, fingerprint=self.fingerprint, next_block=k, Ko=self.Ko, Kv=self.Kv,
                 Kvo=self.Kvo, mo_coeff=self.mo_coeff, coords=self.coords, s=self.s, w=self.w,
                 error=self.error)
        os.replace(tmp, self.path)

    def density(self):
        """dD (nmo, nmo): the remaining row blocks, then the node factors."""
        start = self.next_block
        t0 = t_log = t_save = time.time()
        for k in range(start, len(self.blocks)):
            if self.path is not None and k > start and broadcast(
                    DLIN_CHECKPOINT_S <= 0 or time.time() - t_save > DLIN_CHECKPOINT_S,
                    self.comm):
                self._save(k)                       # rank 0's clock: the same block on every rank
                t_save = time.time()
            if self.rank == 0 and time.time() - t_log > DLIN_PROGRESS_S:
                done = (k - start) / max(1, len(self.blocks) - start)
                spent = time.time() - t0
                print(f'linearized density: row block {k}/{len(self.blocks)}, '
                      f'{spent:.0f} s, about {spent / max(done, 1e-9) - spent:.0f} s left',
                      flush=True)
                t_log = time.time()
            self._accumulate(*self.blocks[k])
        if self.path is not None:
            self._save(len(self.blocks))
        return self._assemble()

    def _accumulate(self, p0, p1):
        """Add the rows [p0, p1) to the node sums K (module docstring)."""
        f = self.f
        o, n, K, dt = f.nocc, f.nmo, f.naux, f.dtype
        nl, m = len(self.s), p1 - p0
        et = self.e - self.mu
        lam = np.exp(-np.outer(self.s, f.omega))                          # (nl, nroots)
        eps = np.exp(np.outer(self.s, np.concatenate([et[:o], -et[o:]])))  # (nl, n)
        if self.vertex:
            Ao, Cv, Ev, Fo = f.row_intermediates(p0, p1)
            G1 = np.concatenate([Ao.transpose(0, 2, 1), Ev], axis=2)       # (m, K, n)
            G2 = np.concatenate([Fo.transpose(0, 2, 1), Cv], axis=2)
            del Ao, Cv, Ev, Fo
        Rt = np.ascontiguousarray(f.rp[:, p0:p1].T).astype(dt)            # (m, K)
        # A_Y(s) for Y = xi, eta stacked over (node, Y): one (nl 2 m, K) matrix
        Ast = np.empty((nl, 2, m, K), dtype=dt)
        for l in range(nl):
            for t, Y in enumerate((f.xi[p0:p1], f.eta[p0:p1])):
                Ast[l, t] = ((f.rho_d * lam[l]) @ Y.T).T
        Ast = Ast.reshape(nl * 2 * m, K)
        Br = np.empty((K, n), dtype=dt)
        rc = self.chunk
        bounds = ([(c, min(c + rc, o)) for c in range(0, o, rc)]
                  + [(c, min(c + rc, n)) for c in range(o, n, rc)])
        for c0, c1 in bounds:                                    # chunks do not straddle o
            r, nr, occ = slice(c0, c1), c1 - c0, c1 <= o
            gam = np.empty((nr, m, n), dtype=dt)
            if occ:
                gam[:, :, :o] = np.matmul(Rt[None], f.doo[r])
                gam[:, :, o:] = np.matmul(Rt[None], f.dov[r])
            else:
                a = slice(c0 - o, c1 - o)
                gam[:, :, :o] = np.tensordot(Rt, f.dov[:, :, a], axes=(1, 1)).transpose(2, 0, 1)
                gam[:, :, o:] = np.matmul(Rt[None], f.dvv[a])
            if self.vertex:
                Ga = np.ascontiguousarray(G1[:, :, r].transpose(2, 0, 1))   # (nr, m, K)
                Gb = np.ascontiguousarray(G2[:, :, r].transpose(2, 0, 1))
                if occ:     # T0 = g2_r . g1_p, T1 = g1_r . g2_p
                    T0 = np.matmul(Gb.transpose(1, 0, 2), G1).transpose(1, 0, 2)
                    T1 = np.matmul(Ga.transpose(1, 0, 2), G2).transpose(1, 0, 2)
                else:       # T0 = g1_r . g2_p, T1 = g2_r . g1_p
                    T0 = np.matmul(Ga.transpose(1, 0, 2), G2).transpose(1, 0, 2)
                    T1 = np.matmul(Gb.transpose(1, 0, 2), G1).transpose(1, 0, 2)
                del Ga, Gb
                left = (gam - 0.5 * T0, gam - 0.5 * T1)
                del T0, T1
            else:
                left = (gam, gam)
            # Q_Y(s)[P, r, q] for every node and Y: one GEMM per internal r
            Q = np.empty((nl, 2, nr, m, n), dtype=dt)
            for j in range(nr):
                rr = c0 + j
                if occ:
                    Br[:, :o], Br[:, o:] = f.doo[rr], f.dov[rr]
                else:
                    Br[:, :o], Br[:, o:] = f.dov[:, :, rr - o].T, f.dvv[rr - o]
                Q[:, :, j] = (Ast @ Br).reshape(nl, 2, m, n)
            for l in range(nl):
                w_r = eps[l, c0:c1].astype(dt)[:, None, None]
                for t in range(2):
                    Xw = (left[t] * w_r).reshape(nr * m, n)
                    Qf = Q[l, t].reshape(nr * m, n)
                    if occ:
                        self.Ko[l] += Xw.T @ Qf
                    else:
                        self.Kv[l] += Xw[:, :o].T @ Qf
                        self.Kvo[l] += Xw[:, o:].T @ Qf[:, :o]
            del left, gam, Q

    def _assemble(self):
        """dD from the node sums: oo -f_p f_q, vv +f_p f_q (divided
        differences), ov numerators over (e_a - e_i)."""
        o, n = self.f.nocc, self.f.nmo
        e, et = self.e, self.e - self.mu
        dD = np.zeros((n, n))
        ovnum = np.zeros((o, n - o))
        for l, (s, w) in enumerate(zip(self.s, self.w)):
            # R_pq = K_pq + K_qp, K = chi_a chi_a - chi_b chi_a / 2 summed over the poles
            Koo = self.Kv[l][:, :o]
            Kvv = self.Ko[l][o:, o:]
            Kov_o = self.Ko[l][:o, o:] + self.Ko[l][o:, :o].T
            Kov_v = self.Kv[l][:, o:] + self.Kvo[l].T
            dD[:o, :o] -= w * divided_exp(et[:o], et[:o], s) * (Koo + Koo.T)
            dD[o:, o:] += w * divided_exp(-et[o:], -et[o:], s) * (Kvv + Kvv.T)
            ovnum -= w * Kov_o * np.exp(-et[o:] * s)[None, :]
            ovnum += w * np.exp(et[:o] * s)[:, None] * Kov_v
        dD[:o, o:] = ovnum / (e[None, o:] - e[:o, None])
        dD[o:, :o] = dD[:o, o:].T
        return 0.5 * (dD + dD.T)


def broadcast_all(x, comm):
    """[x of rank 0, x of rank 1, ...] (x itself outside a distribution)."""
    if comm is None or comm.Get_size() == 1:
        return [x]
    return comm.allgather(x)


def together(fn, comm):
    """fn() on every rank; where it raises on any rank, a ValueError naming each
    rank's error is raised on every rank, so no rank waits in a collective for
    one that stopped."""
    try:
        value, error = fn(), None
    except (ValueError, OSError) as exc:
        value, error = None, f'{type(exc).__name__}: {exc}'
    errors = broadcast_all(error, comm)
    if any(errors):
        raise ValueError('; '.join(f'rank {r}: {e}' for r, e in enumerate(errors) if e))
    return value
