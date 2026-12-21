"""Closed-shell RI-CC2 in spin-adapted form on the T1-dressed DF factors: the ground-state singles residual and
energy, the singles block A_11 of the Jacobian, and the folded doubles A_12 (w - D2)^-1 A_21 on the right and on the
left, with the doubles built one occupied tile at a time and never held whole (the structure of RI-CC2: Haettig,
Weigend, JCP 113, 5154 (2000); in MBPTcode the same as the ADC(2) fold, ee_ri_fold.py).

Notation. X[Q, p, q] = the T1-dressed factors (1 - T) B^Q (1 + T) (dfbase.hamiltonian.dressed), so (pq|rs)^ =
sum_Q X_pq X_rs; X_ov is the bare B_ov. F = the dressed Fock matrix. Spin-flip parity s = +1 (singlet), -1 (triplet).
Vectors r1, l1 are (vir, occ); doubles r2 = (aaaa, abab) blocks (a, b, i, j) as dfbase.space.

Right. A_21 r1 is the pair product of the rank-naux factors Z = X_vv r - r X_oo and X_vo,
    H(a,b,i,j) = sum_Q Z_ai X_bj,   r2_abab = H + s H(b,a,j,i),   r2_aaaa = S - S(b,a,i,j),   S = H + H(b,a,j,i),
each divided by (w - D2). A_12 needs only u = r2_abab + r2_aaaa: with G^Q_ci = sum_jb u(c,b,i,j) X_jb,
    (A_12 r2)_ai = sum_jb F_jb u(a,b,i,j) + sum_Qc X^Q_ac G^Q_ci - sum_Qk G^Q_ak X^Q_ki,
and u = (2 S - S~) / (w - D2) for a singlet, (2 H - S~) / (w - D2) for a triplet (~: a <-> b). A_11 r1 is
    (F_vv + M) r - r (F_oo - N) + (1 + s) X_vo c - sum_Q X_vv r X_oo + sum_kc M_s(ai, ck) w_kc,
c_Q = sum_jb X_jb r_bj, with the ground-state intermediates M_ab = -sum_Qk Gt_ak X_kb, N_ji = -sum_Qc X_jc Gt_ci
(Gt the G of u_t = t_abab + t_aaaa) and w = 2 C - A (singlet: C_kc = sum_Q X_kc c_Q, A = sum_Q X_ov r X_ov;
M_s(ai, ck) = u_t(a,c,i,k)) or w = A (triplet: M_s(ai, ck) = t_abab(c,a,i,k)).
Left. The transposes: l1 A_12 is the pair product of W = X_vv^T l - l X_oo^T and X_ov plus the outer product l F_ov
(the same spin blocks as H), and l2 A_21 back-transforms G^Q_ci = sum_bj u(c,b,i,j) X_bj with X_vv^T and X_oo^T.
Ground state. T2 = -(ai|bj)^ / D2; Omega_1 = F_vo + A_12 T2 (u = u_t); E = 2 sum_i F_ii - sum_ij [2 (jj|ii)^ -
(ji|ij)^] + sum_Qja X_ja Gt_aj. All equal the pdaggerq term lists of drivers.ee (tests/test_cc2_fold.py).

Ranks. The occupied tiles (CC2_TILE_ELEMENTS elements of the doubles at most, at least CC2_MIN_TILES of them, sizes
independent of the rank count) are dealt round-robin over the ranks of the current communicator and every tile's
singles contribution is summed in tile order (ordered_sum): the same bits on every rank and at every rank count.
The rank-naux factors (Z, W) and A_11 are replicated.

Tile kernels (public, for the folded CC2 Lagrangian of gradients.cc2): `tiles` / `mine` (the tile list and this
rank's share), `factors` (the pair factors of a singles vector), `pair` (H, H^T of one tile), `folded` and
`spin_blocks` (u (w - D2) and the spin blocks of a tile), `scaled`, `denominator`, `back` (a tile's singles and G),
`t2_tile` and `ms_tile` (T2 and M_s of a tile), `pair_overlap` (the doubles' <l2|r2> of two singles vectors). With t2ab=None no doubles-sized array is held: T2 and M_s are made
per tile wherever they are read.

Array module. The kernel is written once over xp (numpy, or CuPy for the CC2 products on a device: cc3.cc2_on_device).
With xp = numpy every operation is the host operation, bit for bit. With a device xp the factors, layouts, tiles and
ground-state intermediates live on the device, the vectors come in and go out on the host, and the tiles' singles
contributions are summed on the host in tile order (the same ordered_sum), so the result does not depend on the rank
count; cuBLAS sums in another order than the host BLAS, so the device images agree with the host's to rounding (the
device bars of dfbase.device), not bitwise. The places where the two routes differ in the operation, not in the module:
the threaded in-place `folded` and `scaled` of the host against array expressions on the device, the einsum of
`_ms_apply` on the host against one matrix-vector product per tile on the device. The explicit doubles (t2, doubles) are
made on the host on either route; the ground state (ground, the intermediates M, N, M_s) is made on the device when the
kernel is asked for it (ground_on_device) and on the host otherwise.
"""
import numpy as np

from src.SingleReference.CC.dfbase.device import to_host

from src.Base.numerics.constants import CC2_MIN_TILES, CC2_TILE_ELEMENTS
from src.Base.utils.parallel.mpi_grid import current_comm, ordered_sum
from src.SingleReference.CC.dfbase.hamiltonian import accumulate, assemble, threaded


class CC2Fold:
    """The CC2 pieces of one dressed Hamiltonian hd (dfbase.hamiltonian.dressed) and spin parity s; t2ab (a, b, i, j)
    the ground-state doubles (pair-symmetric, closed shell), or None: then T2 = -(ai|bj)^ / D2 and M_s are made per
    occupied tile wherever they are read (t2_tile, ms_tile), and no doubles-sized array is held (the route of the
    folded CC2 Lagrangian, gradients.cc2; the EE-CC3 solves pass their t2ab). xp: the array module of the products
    (numpy, or CuPy); ground_on_device: with a device xp, make the ground state (ground, the intermediates M, N, M_s)
    on the device too instead of on the host (the host route of the module docstring when False)."""

    def __init__(self, hd, eps, no, s, t2ab=None, comm=None, xp=np, ground_on_device=False):
        (x, y), = hd.pairs['abab']
        if x is not y or hd.parity != 1:
            raise ValueError('CC2Fold needs the T1-dressed Hamiltonian (one factor for both electrons)')
        n = x.shape[1]
        self.xp = xp
        self.no, self.nv, self.naux, self.s = no, n - no, x.shape[0], float(s)
        self._args, self._host_kernel = (hd, eps, no, s, t2ab, comm), None
        self._ground_here = xp is np or ground_on_device
        o, v = slice(0, no), slice(no, n)
        f = hd.f['aa']
        put = self._put
        self.foo, self.fvv, self.fov, self.fvo = (put(np.ascontiguousarray(f[a, b])) for a, b in ((o, o), (v, v), (o, v),
                                                                                                    (v, o)))
        self.xoo, self.xov, self.xvo = (put(np.ascontiguousarray(x[:, a, b])) for a, b in ((o, o), (o, v), (v, o)))
        # the (vir, vir) block stays a view of the dressed factors on the host (no v^2 naux copy): its contractions are
        # batched over the auxiliary index and summed; on a device it is copied there
        self.xvv = x[:, v, v] if xp is np else put(np.ascontiguousarray(x[:, v, v]))
        eps = np.asarray(eps)
        self.eo, self.ev = put(eps[:no]), put(eps[no:])
        self.comm = current_comm() if comm is None else comm
        rank, size = (0, 1) if self.comm is None else (self.comm.Get_rank(), self.comm.Get_size())
        nv = self.nv
        kt = max(1, min(CC2_TILE_ELEMENTS // (no * nv * nv), -(-no // CC2_MIN_TILES)))
        self.tiles = [(k0, min(k0 + kt, no)) for k0 in range(0, no, kt)]
        self.mine = [(t, k0, k1) for t, (k0, k1) in enumerate(self.tiles) if t % size == rank]
        self.t2ab, self._lay, self._gs = t2ab, {}, None

    def _put(self, a):
        """a on this kernel's device (the identity for numpy)."""
        return a if self.xp is np else self.xp.asarray(a)

    def _host(self):
        """This kernel on the host: itself for numpy, else a numpy kernel of the same inputs (the explicit doubles and,
        unless ground_on_device, the ground state are made there)."""
        if self.xp is np:
            return self
        if self._host_kernel is None:
            hd, eps, no, s, t2ab, comm = self._args
            self._host_kernel = CC2Fold(hd, eps, no, s, t2ab, self.comm)
        return self._host_kernel

    # ---- layouts, made once ------------------------------------------------------------------------------------
    def _layout(self, name):
        if name not in self._lay:
            xp, no, nv, naux = self.xp, self.no, self.nv, self.naux
            if name == 'xvo_t':          # [Q, (j, b)] = X_bj
                a = self.xvo.transpose(0, 2, 1).reshape(naux, no * nv)
            elif name == 'xvo_i':        # [i, a, Q] = X_ai
                a = self.xvo.transpose(2, 1, 0)
            elif name == 'xov_e':        # [Q + 1, (j, b)]: X_jb and F_jb
                a = xp.concatenate([self.xov.reshape(naux, no * nv), self.fov.reshape(1, no * nv)])
            elif name == 'xov_ie':       # [i, a, Q + 1]: X_ia and F_ia
                a = xp.concatenate([self.xov.transpose(1, 2, 0), self.fov[:, :, None]], axis=2)
            elif name == 'xov_j':        # [j, (Q, c)]
                a = self.xov.transpose(1, 0, 2).reshape(no, naux * nv)
            self._lay[name] = xp.ascontiguousarray(a)
        return self._lay[name]

    def denominator(self, k0, k1):
        """D2 of the tile's rows, [i, a, j, b] = e_a + e_b - e_i - e_j."""
        ev, eo = self.ev, self.eo
        return (ev[None, :, None, None] + ev[None, None, None, :]) - (eo[k0:k1, None, None, None] + eo[None, None, :,
                                                                                                         None])

    def _sum(self, parts, shape):
        """The tiles' contributions (host arrays) summed in tile order."""
        return ordered_sum(parts, self.comm, shape=shape, onto=np.zeros(shape))

    # ---- doubles of one tile -----------------------------------------------------------------------------------
    def pair(self, p, pf, q, qf, k0, k1):
        """(H, H^T) of a tile, [i, a, j, b]: H = sum_m p[i, a, m] qf[m, (j, b)] and
        H^T = sum_m q[i, a, m] pf[m, (j, b)]."""
        kt, no, nv = k1 - k0, self.no, self.nv
        m = p.shape[2]
        h = (p[k0:k1].reshape(kt * nv, m) @ qf).reshape(kt, nv, no, nv)
        ht = (q[k0:k1].reshape(kt * nv, m) @ pf).reshape(kt, nv, no, nv)
        return h, ht

    def folded(self, h, ht):
        """u (w - D2) of the tile: 2 S - S~ (singlet) or 2 H - S~ (triplet), S = H + H^T, ~ = a <-> b. On the host made
        in h (ht becomes S), threaded over the virtual rows (dfbase.hamiltonian.assemble: the same bits at any thread
        count); on a device as array expressions."""
        if self.xp is not np:
            st = h + ht
            return 2.0 * (st if self.s > 0 else h) - st.transpose(0, 3, 2, 1)
        accumulate(ht, [(1.0, h)], axis=1)
        assemble(h, [(2.0, ht if self.s > 0 else h), (-1.0, ht.transpose(0, 3, 2, 1))], axis=1)
        return h

    def spin_blocks(self, h, ht, k0, k1, omega):
        """(aaaa, abab) / (w - D2) of the tile, as (a, b, i, j) arrays over the tile's i."""
        d = omega - self.denominator(k0, k1)
        st = h + ht
        aa = (st - st.transpose(0, 3, 2, 1)) / d
        ab = (h + self.s * ht) / d
        return aa.transpose(1, 3, 0, 2), ab.transpose(1, 3, 0, 2)

    def scaled(self, u0, k0, k1, dens):
        """u0 / (w - D2)^power of the tile for each (w, power) of dens, stacked; on the host threaded over the virtual
        rows with D2 made per block, on a device made from the tile's D2 at once."""
        xp, ev, eo = self.xp, self.ev, self.eo
        out = xp.empty((len(dens),) + u0.shape)
        if xp is not np:
            d2 = self.denominator(k0, k1)
            for n, (w, power) in enumerate(dens):
                x = w - d2
                out[n] = u0 / (x if power == 1 else x ** power)
            return out
        for n, (w, power) in enumerate(dens):
            def work(ix, o=out[n], w=w, power=power):
                a = ix[1]
                x = w - ((ev[None, a, None, None] + ev[None, None, None, :])
                         - (eo[k0:k1, None, None, None] + eo[None, None, :, None]))
                np.divide(u0[ix], x if power == 1 else x ** power, out=o[ix])
            threaded(work, out[n], 1)
        return out

    def back(self, u, k0, k1, side):
        """Singles of the doubles u (p, kt, v, o, v) = u(c, b, i, j) [i, c, j, b] for i in the tile, (p, v, o): right
        sum_jb F_jb u + X_vv G - G X_oo with G from X_ov; left X_vv^T G - X_oo^T G with G from X_vo. Also G (naux,
        p, kt, v) of the right side's X_ov (the ground state's Gt)."""
        xp = self.xp
        p, kt = u.shape[0], k1 - k0
        no, nv, naux = self.no, self.nv, self.naux
        u2 = u.reshape(p * kt * nv, no * nv)
        y = xp.zeros((p, nv, no))
        if side == 'right':
            gam = self._layout('xov_e') @ u2.T                     # [Q + 1, (p, i, c)]
            y[:, :, k0:k1] += gam[-1].reshape(p, kt, nv).transpose(0, 2, 1)
            g = gam[:-1].reshape(naux, p, kt, nv)
        else:
            g = (self._layout('xvo_t') @ u2.T).reshape(naux, p, kt, nv)
        gq = xp.ascontiguousarray(g.transpose(0, 3, 1, 2)).reshape(naux, nv, p * kt)    # [Q, c, (p, i)]
        xvv = self.xvv if side == 'right' else self.xvv.transpose(0, 2, 1)
        vv = xp.matmul(xvv, gq).sum(axis=0)
        y[:, :, k0:k1] += vv.reshape(nv, p, kt).transpose(1, 0, 2)
        go = xp.ascontiguousarray(g.transpose(1, 3, 0, 2)).reshape(p * nv, naux * kt)   # [(p, a), (Q, k)]
        if side == 'right':
            xo = self.xoo[:, k0:k1, :].reshape(naux * kt, no)                            # X_ki
        else:
            xo = xp.ascontiguousarray(self.xoo[:, :, k0:k1].transpose(0, 2, 1)).reshape(naux * kt, no)   # X_ik
        y -= (go @ xo).reshape(p, nv, no)
        return y, g

    def t2_tile(self, k0, k1):
        """T2_abab = -(ai|bj)^ / D2 of the tile's rows, [i, a, j, b] (made from the factors, nothing stored)."""
        xi, xt = self._layout('xvo_i'), self._layout('xvo_t')
        h, _ = self.pair(xi, xt, xi, xt, k0, k1)
        h /= self.denominator(k0, k1)
        h *= -1.0
        return h

    def _tile_t2(self, k0, k1):
        """T2_abab of the tile, [i, a, j, b]: the stored t2ab, or t2_tile when none is stored."""
        if self.t2ab is None:
            return self.t2_tile(k0, k1)
        return self._put(self.t2ab[:, :, k0:k1, :]).transpose(2, 0, 3, 1)

    def _ut(self, k0, k1):
        """u_t = 2 t_abab - t_abab(b, a, i, j) of the tile, [i, c, j, b]."""
        if self.t2ab is None:
            t = self.t2_tile(k0, k1)
            return 2.0 * t - t.transpose(0, 3, 2, 1)
        t = self._put(self.t2ab[:, :, k0:k1, :])
        return (2.0 * t - t.transpose(1, 0, 2, 3)).transpose(2, 0, 3, 1)

    def ms_tile(self, k0, k1):
        """M_s of the tile's rows, [i, a, k, c] = M_s((a, i), (c, k)): u_t(a, c, i, k) (singlet) or t_abab(c, a, i, k)
        (triplet)."""
        if self.s > 0:
            return self._ut(k0, k1)
        return self._tile_t2(k0, k1).transpose(0, 3, 2, 1)

    def _ms_apply(self, w, side):
        """M_s w (right: sum_ck M_s((a, i), (c, k)) w[k, c], (vir, occ)) or l M_s (left: sum_ai l[a, i] M_s((a, i),
        (c, k)), (vir, occ) = [c, k]): the stored M_s, or per tile (dealt over the ranks, summed in tile order) when
        no t2ab is stored."""
        xp, gs, no, nv = self.xp, self._ground_terms(), self.no, self.nv
        if gs['ms'] is not None:
            if side == 'right':
                return (gs['ms'] @ w.T.ravel()).reshape(nv, no)
            return (gs['ms'].T @ w.ravel()).reshape(nv, no)
        parts = []
        for t, k0, k1 in self.mine:
            m = self.ms_tile(k0, k1)
            if xp is not np:             # one matrix-vector product per tile
                kt = k1 - k0
                m = m.reshape(kt * nv, no * nv)
                y = xp.zeros((nv, no))
                if side == 'right':
                    y[:, k0:k1] = (m @ w.ravel()).reshape(kt, nv).T
                else:
                    y = (w[:, k0:k1].T.ravel() @ m).reshape(no, nv).T
            else:
                y = np.zeros((nv, no))
                if side == 'right':
                    y[:, k0:k1] = np.einsum('iakc,kc->ai', m, w, optimize=True)
                else:
                    y = np.einsum('iakc,ai->ck', m, w[:, k0:k1], optimize=True)
            parts.append((t, to_host(y)))
        return self._put(self._sum(parts, (nv, no)))

    # ---- ground state ------------------------------------------------------------------------------------------
    def t2(self):
        """T2_abab = -(ai|bj)^ / D2 (every rank), made one block of the first virtual index at a time (blocks of at
        most CC2_TILE_ELEMENTS elements beside the one doubles-sized result); on the host on either route."""
        if self.xp is not np:
            return self._host().t2()
        no, nv = self.no, self.nv
        xvo = self.xvo.reshape(self.naux, nv * no)
        d1 = self.ev[:, None] - self.eo[None, :]
        out = np.empty((nv, nv, no, no))
        blk = max(1, CC2_TILE_ELEMENTS // (no * nv * no))
        for a0 in range(0, nv, blk):
            a1 = min(a0 + blk, nv)
            g = (xvo[:, a0 * no:a1 * no].T @ xvo).reshape(a1 - a0, no, nv, no).transpose(0, 2, 1, 3)
            np.divide(g, d1[a0:a1, None, :, None] + d1[None, :, None, :], out=out[a0:a1])
            np.negative(out[a0:a1], out=out[a0:a1])
        return out

    def ground(self):
        """(Omega_1 (vir, occ), E) at the dressed Hamiltonian and t2ab: the CC2 singles residual and the energy
        <0|H^ + [H^, T2]|0> (the reference energy included); host arrays."""
        if not self._ground_here:
            return self._host().ground()
        xp, no, nv = self.xp, self.no, self.nv
        parts = []
        for t, k0, k1 in self.mine:
            y, g = self.back(self._ut(k0, k1)[None], k0, k1, 'right')
            e = float(xp.vdot(g[:, 0], self.xov[:, k0:k1, :]))
            parts.append((t, to_host(xp.concatenate([y.ravel(), xp.asarray([e])]))))
        tot = self._sum(parts, (nv * no + 1,))
        dii = xp.einsum('Qii->Qi', self.xoo)
        e_ref = (2.0 * float(xp.trace(self.foo)) - 2.0 * float(xp.sum(dii.sum(1) ** 2))
                 + float(xp.einsum('Qji,Qij->', self.xoo, self.xoo)))
        return to_host(self.fvo) + tot[:-1].reshape(nv, no), e_ref + tot[-1]

    def _ground_terms(self):
        """M (vir, vir), N (occ, occ) and M_s ((a, i), (c, k)) of t2ab, made once (on the device with ground_on_device,
        else on the host and copied)."""
        if self._gs is None:
            gs = (self if self._ground_here else self._host())._make_ground_terms()
            self._gs = {k: None if v is None else self._put(v) for k, v in gs.items()}
        return self._gs

    def _make_ground_terms(self):
        xp, no, nv, naux = self.xp, self.no, self.nv, self.naux
        parts = []
        for t, k0, k1 in self.mine:
            kt = k1 - k0
            g = (self.xov.reshape(naux, no * nv) @ self._ut(k0, k1).reshape(kt * nv, no * nv).T
                 ).reshape(naux, kt, nv)                                       # Gt[Q, k, a]
            m = -(g.reshape(naux * kt, nv).T @ self.xov[:, k0:k1, :].reshape(naux * kt, nv))
            nn = xp.zeros((no, no))
            nn[:, k0:k1] = -(self._layout('xov_j') @ xp.ascontiguousarray(g.transpose(0, 2, 1)).reshape(
                naux * nv, kt))
            parts.append((t, to_host(xp.concatenate([m.ravel(), nn.ravel()]))))
        tot = self._sum(parts, (nv * nv + no * no,))
        t = self.t2ab
        if t is None:
            ms = None                 # applied per tile (_ms_apply)
        else:
            t = self._put(t)
            if self.s > 0:
                ms = xp.ascontiguousarray(2.0 * t.transpose(0, 2, 1, 3) - t.transpose(1, 2, 0, 3)).reshape(nv * no,
                                                                                                             nv * no)
            else:
                ms = xp.ascontiguousarray(t.transpose(1, 2, 0, 3)).reshape(nv * no, nv * no)
        return dict(fvv=to_host(self.fvv) + tot[:nv * nv].reshape(nv, nv),
                    foo=to_host(self.foo) - tot[nv * nv:].reshape(no, no), ms=ms)

    # ---- singles block -----------------------------------------------------------------------------------------
    def a11(self, r):
        """A_11 r1 (every rank); a host array."""
        xp = self.xp
        gs, s, naux, no, nv = self._ground_terms(), self.s, self.naux, self.no, self.nv
        r = xp.asarray(r)
        y = gs['fvv'] @ r - r @ gs['foo']
        xovf = self.xov.reshape(naux, no * nv)
        c = xovf @ r.T.ravel()
        y += (1.0 + s) * (c @ self.xvo.reshape(naux, nv * no)).reshape(nv, no)
        y -= xp.matmul(self.xvv, xp.matmul(r, self.xoo)).sum(axis=0)
        xr = xp.matmul(self.xov, r)                                              # [Q, k, j]
        w = xp.ascontiguousarray(xr.transpose(1, 0, 2)).reshape(no, naux * no) @ self.xov.reshape(naux * no, nv)
        if s > 0:
            w = 2.0 * (c @ xovf).reshape(no, nv) - w
        y += self._ms_apply(w, 'right')
        return to_host(y)

    def a11_left(self, l):
        """l1 A_11 (every rank); a host array."""
        xp = self.xp
        gs, s, naux, no, nv = self._ground_terms(), self.s, self.naux, self.no, self.nv
        l = xp.asarray(l)
        y = gs['fvv'].T @ l - l @ gs['foo'].T
        xovf = self.xov.reshape(naux, no * nv)
        c = self.xvo.reshape(naux, nv * no) @ l.ravel()
        y += (1.0 + s) * (c @ xovf).reshape(no, nv).T
        y -= xp.matmul(self.xvv.transpose(0, 2, 1), xp.matmul(l, self.xoo.transpose(0, 2, 1))).sum(axis=0)
        v = self._ms_apply(l, 'left')                                            # [c, k]
        xv = xp.matmul(self.xov, v)                                              # [Q, i, k]
        ex = xp.ascontiguousarray(xv.transpose(1, 0, 2)).reshape(no, naux * no) @ self.xov.reshape(naux * no, nv)
        if s > 0:
            ex = 2.0 * ((xovf @ v.T.ravel()) @ xovf).reshape(no, nv) - ex
        return to_host(y + ex.T)

    # ---- folded doubles ----------------------------------------------------------------------------------------
    def factors(self, x, side):
        """(p, pf, q, qf) of the pair product of a singles vector: right (Z, X_vo), left (W | l, X_ov | F_ov)."""
        xp, no, nv, naux = self.xp, self.no, self.nv, self.naux
        x = xp.asarray(x)
        if side == 'right':
            z = xp.matmul(self.xvv, x) - xp.matmul(x, self.xoo)
            return (xp.ascontiguousarray(z.transpose(2, 1, 0)), xp.ascontiguousarray(z.transpose(0, 2, 1)).reshape(
                naux, no * nv), self._layout('xvo_i'), self._layout('xvo_t'))
        w = xp.matmul(self.xvv.transpose(0, 2, 1), x) - xp.matmul(x, self.xoo.transpose(0, 2, 1))
        p = xp.concatenate([w.transpose(2, 1, 0), x.T[:, :, None]], axis=2)
        pf = xp.concatenate([w.transpose(0, 2, 1).reshape(naux, no * nv), x.T.reshape(1, no * nv)])
        return xp.ascontiguousarray(p), pf, self._layout('xov_ie'), self._layout('xov_e')

    def images(self, x, dens, side='right'):
        """(A_11 x, [A_12 (w - D2)^-power A_21 x for (w, power) in dens]) on the right, or the left transposes
        (x A_11, [(x A_12 (w - D2)^-power) A_21]); vectors (vir, occ), host arrays."""
        p, pf, q, qf = self.factors(x, side)
        parts = []
        for t, k0, k1 in self.mine:
            h, ht = self.pair(p, pf, q, qf, k0, k1)
            u = self.scaled(self.folded(h, ht), k0, k1, dens)
            del h, ht
            parts.append((t, to_host(self.back(u, k0, k1, side)[0])))
        fold = self._sum(parts, (len(dens), self.nv, self.no))
        return (self.a11(x) if side == 'right' else self.a11_left(x)), list(fold)

    def pair_overlap(self, l1, wl, r1, wr):
        """sum over the doubles of 1/2 l2aa.r2aa + l2ab.r2ab (the determinant metric of dfbase.space.DFSpace.dot), l2 =
        l1 A_12 (wl - D2)^-1 and r2 = (wr - D2)^-1 A_21 r1 made one occupied tile at a time and never held whole; the
        tiles dealt over the ranks and summed in tile order (the same bits at any rank count)."""
        xp = self.xp
        pl, pr = self.factors(l1, 'left'), self.factors(r1, 'right')
        parts = []
        for t, k0, k1 in self.mine:
            la, lb = self.spin_blocks(*self.pair(*pl, k0, k1), k0, k1, wl)
            ra, rb = self.spin_blocks(*self.pair(*pr, k0, k1), k0, k1, wr)
            parts.append((t, np.array([0.5 * float(xp.vdot(la, ra)) + float(xp.vdot(lb, rb))])))
        return float(self._sum(parts, (1,))[0])

    def doubles(self, x, omega, side='right'):
        """[aaaa, abab] (a, b, i, j) of (w - D2)^-1 A_21 x (right) or x A_12 (w - D2)^-1 (left), every rank; host
        arrays on either route."""
        if self.xp is not np:
            return self._host().doubles(x, omega, side)
        p, pf, q, qf = self.factors(x, side)
        no, nv = self.no, self.nv
        aa, ab = np.empty((nv, nv, no, no)), np.empty((nv, nv, no, no))
        for k0, k1 in self.tiles:
            h, ht = self.pair(p, pf, q, qf, k0, k1)
            aa[:, :, k0:k1], ab[:, :, k0:k1] = self.spin_blocks(h, ht, k0, k1, omega)
        return [aa, ab]
