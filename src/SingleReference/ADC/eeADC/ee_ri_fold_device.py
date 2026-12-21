"""The folded ADC(2) product of ee_ri_fold.RIFoldADC2 on this rank's GPU: the
whole column, singles and doubles, on the device, the host holding only the
solver's vectors.

What lives on the device (`DeviceFold`), per operator's factors and shared by
every operator built from the same RIFactors object:

    L      B^P_ia auxiliary-major, (naux, no nv)
    B_oo   B^P_ij as [P, i, j], and per auxiliary chunk as [i, (j, P)]
    B_vv   this rank's auxiliary chunks [a, P, b] (ee_ri_fold.aux_chunks)
    eo, ev the active orbital energies; x_oo + x_oo^T, x_vv + x_vv^T

A product A_eff(w) U (`apply`), the fold images at several frequencies
(`images`) and the doubles overlap (`doubles_dot`) run the CPU path's
equations (ee_ri_fold's module docstring) with every array on the device:

    singles   the orbital-energy term, the Coulomb and both exchange terms
              (summed over this rank's B_vv chunks), the reaction field (on
              the host: its surface arrays stay there), x_oo / x_vv, K U, and
              T W with the MP1 amplitudes rebuilt per occupied tile from
              (kc|ld) = L L^T on the device (one more pair GEMM per tile and
              product batch; nothing is streamed from the host)
    doubles   per column: the dressed factor Bt from the resident B_oo and
              B_vv chunks; per tile the pair GEMMs, one fused pass forming
              the image numerator Gt, one per frequency scaling it by
              (w - D)^-1 (or its w-derivative), the Gam GEMM and the B_oo half
              of the back-transformation; Gam of every tile kept on the device
              and, per frequency and auxiliary chunk, the B_vv half as one
              (no, nv pc) x (nv pc, nv) product

The host receives one copy per product batch (the batch's results and the
per-tile partial sums of |Y|^2), and nothing of doubles size. Over several
ranks the collectives are the CPU path's: the dressed factor's rows gathered
verbatim, the Gam slices sent to their chunk's owner, tiles summed in tile
order and chunks in chunk order. On one rank the same sums run on the device
in the same order: an IEEE addition rounds the same on host and device, so a
product has the same bits at every rank count. The |Y|^2 and overlap sums are
fixed-order (Base.utils.device.fixed_order_sum's blocks).

Device memory: the resident factors, one tile's working set (tile_gb's
EE_RI_FOLD_TILE_ARRAYS arrays, the dressed factor, one exchange chunk's
arrays) and Gam for as many frequencies as fit beside them, measured against
the device's free memory at construction (EE_RI_DEVICE_FREE_FRACTION of it).
Where the factors and one frequency's Gam do not fit, the operator is refused
before any product (DeviceMemoryShort): more ranks (one GPU each, B_vv split
over them) or a smaller tile_gb is the remedy. Where all of a call's
frequencies do not fit at once, they are taken in groups; each frequency's
arithmetic is the same in any grouping, so the bits are.

The elementwise passes are CuPy ElementwiseKernels whose text is C. On a host
without CUDA a stand-in backend (`BACKEND`, read where an operator is built;
None takes CuPy) runs the same code on NumPy arrays, the kernel text compiled
as a C loop (tests/test_ee_ri_fold_device.py): that checks the arithmetic and
the bookkeeping, not the device.
"""
import math
import weakref

import numpy as np

from src.Base.numerics.constants import (BYTES_PER_GB, DEVICE_SUM_BLOCK,
                                         EE_RI_DEVICE_FREE_FRACTION, EE_RI_EXCHANGE_ARRAYS,
                                         EE_RI_FOLD_TILE_ARRAYS)
from src.Base.utils.device import device_of, free_bytes as device_free_bytes
from src.Base.utils.parallel.mpi_grid import (allgather_ranges, exchange_blocks,
                                              ordered_chain_sum, ordered_sum, reduce_sum)

#: The array backend of layout.device 'gpu' (None: CuPy where it runs); a
#: test puts a stand-in here (module docstring).
BACKEND = None

# the device copies of each RIFactors object, freed with it
_RESIDENT = weakref.WeakKeyDictionary()


class DeviceMemoryShort(RuntimeError):
    """The factors and one frequency's working set do not fit the device's
    free memory."""


# Each kernel runs once per element i of a tile's (k, c, l, d) array, k the
# tile's own occupied index; x the element (k, d, l, c) of its exchange partner.
_INDEX = r"""
    long long q = i; const long long d = q % nv; q /= nv;
    const long long l = q % no; q /= no; const long long c = q % nv;
    const long long k = q / nv;
"""
# the image numerator: unscaled 2 S - S~ (singlet, S = H + H^T) or 2 H - S~
# (triplet); scaled (c_os + c_ss) S - c_ss S~, c_os (H - H^T) + c_ss (S - S~)
_GT = _INDEX + r"""
    const long long x = ((k * nv + d) * no + l) * nv + c;
    const double sx = H[x] + HT[x];
    if (!scaled) { G = singlet ? 2.0 * (H[i] + HT[i]) - sx : 2.0 * H[i] - sx; }
    else if (singlet) { G = (c_os + c_ss) * (H[i] + HT[i]) - c_ss * sx; }
    else { G = c_os * (H[i] - HT[i]) + c_ss * (H[i] + HT[i] - sx); }
"""
# Gt / (w - D), D_kcld = e_c + e_d - e_k - e_l
_R = _INDEX + r"""
    const double x = w - (ev[c] + ev[d] - eo[k0 + k] - eo[l]);
    R = G[i] / x;
"""
# its w-derivative, -Gt / (w - D)^2
_R2 = _INDEX + r"""
    const double x = w - (ev[c] + ev[d] - eo[k0 + k] - eo[l]);
    R = -G[i] / (x * x);
"""
# the |Y|^2 summand at w: singlet w^2 S (S - S~/2), triplet
# w^2 [(H - H^T)^2 / 2 + (S - S~)^2 / 4]; scaled, the weights of ee_ri_fold
_N = _INDEX + r"""
    const long long x = ((k * nv + d) * no + l) * nv + c;
    const double y = 1.0 / (w - (ev[c] + ev[d] - eo[k0 + k] - eo[l]));
    const double s = H[i] + HT[i], sx = H[x] + HT[x];
    if (scaled && singlet) {
        N = y * y * (0.5 * c_os * s * s + 0.25 * c_ss * (s - sx) * (s - sx)); }
    else if (scaled) { const double a = H[i] - HT[i], b = s - sx;
        N = y * y * (0.5 * c_os * a * a + 0.25 * c_ss * b * b); }
    else if (singlet) { N = y * y * s * (s - 0.5 * sx); }
    else { const double a = H[i] - HT[i], b = s - sx;
           N = y * y * (0.5 * a * a + 0.25 * b * b); }
"""
# the overlap summand of the images of columns r at wr and s at ws,
# y = 1 / ((wr - D)(ws - D)), with _N's weights
_O = _INDEX + r"""
    const long long x = ((k * nv + d) * no + l) * nv + c;
    const double D = ev[c] + ev[d] - eo[k0 + k] - eo[l];
    const double y = 1.0 / ((wr - D) * (ws - D));
    const double sr = Hr[i] + HTr[i], ss = Hs[i] + HTs[i];
    const double sxs = Hs[x] + HTs[x];
    if (scaled && singlet) { const double sxr = Hr[x] + HTr[x];
        O = y * (0.5 * c_os * sr * ss + 0.25 * c_ss * (sr - sxr) * (ss - sxs)); }
    else if (scaled) { const double sxr = Hr[x] + HTr[x];
        O = y * (0.5 * c_os * (Hr[i] - HTr[i]) * (Hs[i] - HTs[i])
                 + 0.25 * c_ss * (sr - sxr) * (ss - sxs)); }
    else if (singlet) { O = y * sr * (ss - 0.5 * sxs); }
    else { const double sxr = Hr[x] + HTr[x];
           O = y * (0.5 * (Hr[i] - HTr[i]) * (Hs[i] - HTs[i])
                    + 0.25 * (sr - sxr) * (ss - sxs)); }
"""
# the spin channel's MP1 amplitude from I = (kc|ld): singlet
# [(c_os + c_ss) I - c_ss I~] / D, triplet [(c_ss - c_os) I - c_ss I~] / D
# (c_os = c_ss = 1: ADC(2))
_T = _INDEX + r"""
    const long long x = ((k * nv + d) * no + l) * nv + c;
    const double D = ev[c] + ev[d] - eo[k0 + k] - eo[l];
    T = (singlet ? (c_os + c_ss) * I[i] - c_ss * I[x]
                 : (c_ss - c_os) * I[i] - c_ss * I[x]) / D;
"""


def _kernels(xp):
    """The elementwise kernels of the module on the backend xp."""
    k = xp.ElementwiseKernel
    w = ('raw float64 G, raw float64 eo, raw float64 ev, int64 k0, int64 nv, '
         'int64 no, float64 w')
    return {
        'gt': k('raw float64 H, raw float64 HT, int64 nv, int64 no, bool singlet, '
                'bool scaled, float64 c_os, float64 c_ss', 'float64 G', _GT, 'ee_fold_gt'),
        'r': k(w, 'float64 R', _R, 'ee_fold_r'),
        'r2': k(w, 'float64 R', _R2, 'ee_fold_r2'),
        'n': k('raw float64 H, raw float64 HT, raw float64 eo, raw float64 ev, '
               'int64 k0, int64 nv, int64 no, float64 w, bool singlet, '
               'bool scaled, float64 c_os, float64 c_ss', 'float64 N', _N, 'ee_fold_n'),
        'o': k('raw float64 Hr, raw float64 HTr, raw float64 Hs, raw float64 HTs, '
               'raw float64 eo, raw float64 ev, int64 k0, int64 nv, int64 no, '
               'float64 wr, float64 ws, bool singlet, bool scaled, float64 c_os, '
               'float64 c_ss', 'float64 O', _O, 'ee_fold_o'),
        't': k('raw float64 I, raw float64 eo, raw float64 ev, int64 k0, int64 nv, '
               'int64 no, bool singlet, float64 c_os, float64 c_ss', 'float64 T', _T,
               'ee_fold_t'),
    }


def free_bytes(dev):
    """The device's free memory in bytes (`device.free_bytes`), its pools'
    cached blocks handed back first (`Device.release`): the factors placed
    next are large and stay."""
    dev.release()
    return int(device_free_bytes(dev.xp))


class DeviceFold:
    """The device half of an RIFoldADC2 `op` (module docstring), on the device
    of the run's Numerics (`numerics`, layout.device 'gpu'). Every method is a
    collective where op's are."""

    def __init__(self, op, numerics):
        self.op = op
        self.dev = device_of(numerics, backend=BACKEND)
        xp = self.xp = self.dev.xp
        f = op.f
        self.no, self.nv, self.n, self.naux = op.no, op.nv, op.n, f.naux
        self.singlet = op.spin == 'singlet'
        self.size, self.rank, self.comm = op.size, op.rank, op.comm
        # spin-component scaling: (scaled, c_os, c_ss); unscaled keeps ADC(2)'s
        # own arithmetic
        self.scs = (False, 1.0, 1.0) if op.scs is None else (True,) + tuple(op.scs)
        self.res, short = self._resident(f)
        self.need = self._working_bytes()
        room, free = 0, None
        if self.res is not None:
            free = free_bytes(self.dev)
            room = EE_RI_DEVICE_FREE_FRACTION * free - self.need['working']
            room = int(room // self.need['gam_node']) if room > 0 else 0
        # every rank takes the frequencies in the same groups and refuses together:
        # the products are collectives
        rooms = [room] if self.comm is None or self.size == 1 else self.comm.allgather(room)
        self.node_room = min(rooms)
        if short is not None:
            raise DeviceMemoryShort(short)
        if self.node_room < 1:
            if room >= 1:
                raise DeviceMemoryShort('another rank\'s device cannot hold the folded '
                                        'ADC(2) product (its refusal names the sizes)')
            raise DeviceMemoryShort(
                f'the folded ADC(2) product needs {self._gb(self.need["working"])} GB of '
                f'working set and {self._gb(self.need["gam_node"])} GB per frequency beside '
                f'the {self._gb(self.need["resident"])} GB of resident factors; the device has '
                f'{self._gb(free)} GB free (of it {EE_RI_DEVICE_FREE_FRACTION:g} used): run '
                f'on more ranks, one GPU each (B_vv is split over them), or with a smaller '
                f'numerics.layout.tile_gb')
        self.delta = self.dev.to_device(op.delta)
        self.k = _kernels(xp)

    def take_intermediates(self):
        """x_oo + x_oo^T and (x_vv + x_vv^T)^T of op's amplitude pass to the
        device (once op's _setup has made them)."""
        op = self.op
        self.xo = self.dev.to_device(op.xo)
        self.xvT = self.dev.to_device(np.ascontiguousarray(op.xv.T))

    # ---- the MP1 amplitude pass ---------------------------------------------------

    def amplitude_pass(self):
        """[e_mp2, the x diagonal, x_oo, x_vv] packed, as
        ee_ri_fold.RIFoldADC2._amplitude_pass, on the device: per occupied tile
        (kc|ld) = L L^T, the spin channel's amplitudes and the four sums as
        device GEMMs and reductions, the tiles summed in tile order there; one
        copy back. The same sums as the host's in another order of the
        additions (round-off). Each tile's addend is computed alike on every
        rank count and _tile_sum adds them in tile order (ordered_sum's order
        across ranks), so the bits do not depend on the rank count."""
        op = self.op
        xp, up = self.xp, self.dev.to_device
        no, nv = self.no, self.nv
        L2 = self.res['L2']
        eo, ev = self.res['eo'], self.res['ev']
        w = op.weights
        cs, css = w.cos + w.css, w.css
        singlet = self.singlet
        size = 1 + no * nv + no * no + nv * nv
        parts = []
        for t, (k0, k1) in op.my_tiles:
            kt = k1 - k0
            I = (L2[:, k0 * nv:k1 * nv].T @ L2).reshape(kt, nv, no, nv)
            Ix = I.transpose(0, 3, 2, 1)
            D = (ev.reshape(1, nv, 1, 1) + ev.reshape(1, 1, 1, nv)
                 - eo[k0:k1].reshape(kt, 1, 1, 1) - eo.reshape(1, 1, no, 1))
            tau = (cs * I - css * Ix) / D
            e_t = -(I * tau).sum()
            if singlet:
                xd = ((2.0 * I - Ix) * tau).sum(axis=(0, 1))
            else:
                xd = (-Ix * ((css - w.cos) * I - css * Ix) / D).sum(axis=(0, 1))
            del D
            Io = I.transpose(2, 0, 1, 3).reshape(no, -1)
            To = tau.transpose(2, 0, 1, 3).reshape(no, -1)
            xo = 0.5 * (Io @ To.T)
            del Io, To
            Iv = xp.ascontiguousarray(I.transpose(1, 0, 2, 3)).reshape(nv, -1)
            Tv = xp.ascontiguousarray(tau.transpose(1, 0, 2, 3)).reshape(nv, -1)
            xv = 0.5 * (Iv @ Tv.T)
            del Iv, Tv, I, Ix, tau
            parts.append((t, xp.concatenate([e_t.reshape(1), xd.reshape(-1), xo.reshape(-1),
                                             xv.reshape(-1)])))
        return self.dev.to_host(self._tile_sum(parts, (size,)))


    # ---- the relaxed density's tiles ------------------------------------------

    def tile_backend(self):
        """Where ee_relaxed_density computes the occupied tiles of its pieces on
        this device (its _HostTiles' members on the resident factors), at every
        rank count: L and B_oo are whole on every rank, the dressed factor is
        _dressed's (gathered verbatim), so a tile's addends are the same bits
        on any rank count."""
        return _TileBackend(self)

    @staticmethod
    def _gb(b):
        return f'{b / BYTES_PER_GB:.2f}'

    # ---- residency ---------------------------------------------------------

    def _resident(self, f):
        """(the factors' device copies, None) made once per RIFactors object
        and device (the singlet and triplet operators of one factor share
        them); (None, the refusal's text) where they cannot fit, before any
        copy."""
        key = (self.dev.index, tuple(self.op.my_chunks))
        held = _RESIDENT.get(f, {})
        if key in held:
            return held[key], None
        op, no, nv, naux = self.op, self.no, self.nv, self.naux
        nbytes = self._resident_bytes()
        free = free_bytes(self.dev)
        if nbytes > EE_RI_DEVICE_FREE_FRACTION * free:
            return None, (f'the folded ADC(2) factors of this rank take {self._gb(nbytes)} '
                          f'GB; the device has {self._gb(free)} GB free (of it '
                          f'{EE_RI_DEVICE_FREE_FRACTION:g} used): run on more ranks, one '
                          f'GPU each (B_vv is split over them)')
        up = self.dev.to_device
        res = {'L2': up(np.ascontiguousarray(f.LT.reshape(naux, -1))),
               'BooP': up(np.ascontiguousarray(f.BooP)),
               'eo': up(f.eo), 'ev': up(f.ev), 'bvv': {}, 'boo2': {}, 'bytes': nbytes}
        for c in op.my_chunks:
            p0, p1 = op.chunks[c]
            res['bvv'][c] = up(np.ascontiguousarray(f.bvv(c, p0, p1)))
            # B_ikP of the chunk as [i, (k, P)], for the oovv exchange
            res['boo2'][c] = up(np.ascontiguousarray(f.Boo[:, :, p0:p1]).reshape(no, -1))
        held[key] = res
        _RESIDENT[f] = held
        return res, None

    def _working_bytes(self):
        """Bytes beside the resident factors (module docstring): 'working' one
        tile and one exchange chunk, 'gam_node' Gam of this rank's tiles at
        one frequency, 'resident' the factors."""
        op, no, nv, naux, n = self.op, self.no, self.nv, self.naux, self.n
        pc = max((op.chunks[c][1] - op.chunks[c][0] for c in op.my_chunks), default=0)
        tile = EE_RI_FOLD_TILE_ARRAYS * op.kt * nv * n
        working = 8 * (tile + 2 * naux * n + EE_RI_EXCHANGE_ARRAYS * pc * nv * nv
                       + op.kt * nv * naux)
        rows = sum(k1 - k0 for _, (k0, k1) in op.my_tiles) * nv
        return {'working': working, 'gam_node': 8 * max(rows, 1) * naux,
                'resident': self._resident_bytes()}

    def _resident_bytes(self):
        """Bytes of this rank's resident factors: L, B_oo twice, its B_vv chunks."""
        op, no, nv, naux = self.op, self.no, self.nv, self.naux
        return 8 * (naux * no * nv + 2 * naux * no * no + nv * nv * sum(
            op.chunks[c][1] - op.chunks[c][0] for c in op.my_chunks))

    # ---- the fold diagonal's model ----------------------------------------------

    def fold_diag_sums(self, lap_t):
        """(P (nt, nv), H (nt, no)) of ee_ri_fold.RIFoldADC2._fold_diag_setup at
        the Laplace points lap_t, on the device, in the host pass's layout: the
        virtuals dealt round-robin over the ranks in batches of tile_gb, each
        virtual's B_vv rows whole on its rank (op._bvv_rows, every rank calls)
        and its sum one fixed-shape product X_t B_a; X_t = L e^(-t D) L^T per
        point and batch (the rows from the resident chunks on one rank). Each virtual's value is computed alike on every rank
        count and the ranks' rows are disjoint (reduce_sum exact), so the bits
        do not depend on the rank count; against the host they differ in
        round-off (device GEMMs and reductions)."""
        op = self.op
        up, host = self.dev.to_device, self.dev.to_host
        f, no, nv, naux = op.f, self.no, self.nv, self.naux
        eo, ev = f.eo, f.ev
        gap = ev.min() - eo.max()
        eld = (ev[None, :] - eo[:, None]).ravel() - gap
        L2, BooP = self.res['L2'], self.res['BooP']
        Boo2 = BooP.reshape(naux, no * no)
        nt = len(lap_t)
        P, H = np.zeros((nt, nv)), np.empty((nt, no))
        deal = [list(range(r, nv, self.size)) for r in range(self.size)]
        nb = max(1, int(op.tile_gb * BYTES_PER_GB // (8.0 * naux * nv)))
        ecs = [up(np.exp(-t * (ev - ev.min()))) for t in lap_t]
        for b in range(max(1, -(-len(deal[0]) // nb))):
            batch = [d[b * nb:(b + 1) * nb] for d in deal]
            rows = self._bvv_rows(batch)
            for j, t in enumerate(lap_t):
                Xt = (L2 * up(np.exp(-t * eld))[None, :]) @ L2.T
                for a, Ba in zip(batch[self.rank], rows):
                    P[j, a] = float(host((Ba * (Xt @ Ba)).sum(axis=0) @ ecs[j]))
                if b == 0:
                    q = (Boo2 * (Xt @ Boo2)).sum(axis=0).reshape(no, no)
                    H[j] = np.exp(-t * (eo.max() - eo)) @ host(q)
                    del q
                del Xt
            del rows
        return reduce_sum(P, self.comm), H

    def _bvv_rows(self, batch):
        """B^P_ac (naux, nv) on the device for each a in batch[rank]: on one rank the resident B_vv chunks joined
        along P (every chunk is this rank's; no upload), over several ranks the host's rows (op._bvv_rows, every
        rank calls) copied up. The same values either way (joining is exact)."""
        xp, op = self.xp, self.op
        if self.size == 1:
            bvv = self.res['bvv']
            return [xp.concatenate([bvv[c][a] for c in range(len(op.owners))], axis=0) for a in batch[0]]
        return [self.dev.to_device(np.ascontiguousarray(Ba)) for Ba in op._bvv_rows(batch)]

    # ---- sums in the CPU path's order ---------------------------------------

    def _tile_sum(self, parts, shape):
        """The tiles' addends [(t, device array)] summed in tile order onto
        zeros (ordered_sum's order), on the device."""
        xp = self.xp
        if self.size == 1:
            total = xp.zeros(shape)
            for _, a in sorted(parts, key=lambda p: p[0]):
                total += a
            return total
        host = [(t, self.dev.to_host(a)) for t, a in parts]
        return self.dev.to_device(ordered_sum(host, self.comm, shape=shape,
                                              onto=np.zeros(shape)))

    def _chunk_sum(self, terms, shape):
        """This rank's chunk terms {c: device array} summed over every chunk in
        chunk order onto zeros (ordered_chain_sum's order), on the device."""
        xp = self.xp
        op = self.op
        if self.size == 1:
            total = xp.zeros(shape)
            for c in range(len(op.owners)):
                total += terms[c]
            return total
        host = {c: self.dev.to_host(a) for c, a in terms.items()}
        return self.dev.to_device(ordered_chain_sum(host, op.owners, self.comm,
                                                    np.zeros(shape)))

    def _rank_sum(self, a):
        """The sum over ranks of arrays nonzero on disjoint rows (exact)."""
        if self.size == 1:
            return a
        return self.dev.to_device(reduce_sum(self.dev.to_host(a), self.comm))

    def _partials(self, a):
        """fixed_order_sum's block sums of a on the device, (blocks,): their
        correctly rounded sum (math.fsum, on the host) is fixed_order_sum(a)."""
        xp, b = self.xp, DEVICE_SUM_BLOCK
        v = xp.ascontiguousarray(a).reshape(-1)
        size = int(v.size)
        full = size - size % b
        parts = []
        if full:
            parts.append(v[:full].reshape(-1, b) @ xp.ones(b))
        if size > full:
            parts.append((v[full:] @ xp.ones(size - full)).reshape(1))
        return xp.concatenate(parts) if parts else xp.zeros(0)

    def _ordered_floats(self, values):
        """[(t, float)] of this rank's tiles summed over every rank in tile
        order onto zero."""
        parts = [(t, np.array([v])) for t, v in values]
        return float(ordered_sum(parts, self.comm, shape=(1,), onto=np.zeros(1))[0])

    # ---- singles -------------------------------------------------------------

    def _coulomb(self, X):
        L2 = self.res['L2']
        return L2.T @ (L2 @ X)

    def _exchange(self, X, kinds):
        """ee_ri_fold's _exchange on the device: X (n, m), (len(kinds), n, m)."""
        xp, op, no, nv = self.xp, self.op, self.no, self.nv
        m = X.shape[1]
        Xc = X.reshape(no, nv, m)
        if 'ovov' in kinds:
            Xcat = xp.ascontiguousarray(Xc.transpose(1, 0, 2)).reshape(nv, no * m)
        if 'oovv' in kinds:
            Xs = xp.ascontiguousarray(Xc.transpose(2, 0, 1)).reshape(m * no, nv)
        LT = self.res['L2'].reshape(self.naux, no, nv)
        terms = {}
        for c in op.my_chunks:
            p0, p1 = op.chunks[c]
            pc = p1 - p0
            t = xp.empty((len(kinds), self.n, m))
            for q, kind in enumerate(kinds):
                if kind == 'ovov':
                    LTc = LT[p0:p1].reshape(pc * no, nv)
                    Z = (LTc @ Xcat).reshape(pc, no, no, m)
                    Zt = xp.ascontiguousarray(Z.transpose(3, 1, 0, 2)).reshape(m * no, pc * no)
                    t[q] = (Zt @ LTc).reshape(m, self.n).T
                    del Z, Zt
                else:
                    Bc = self.res['bvv'][c].reshape(nv, pc * nv)
                    Y = (Xs @ Bc).reshape(m, no * pc, nv)
                    t[q] = xp.matmul(self.res['boo2'][c], Y).reshape(m, self.n).T
                    del Y
            terms[c] = t
        return self._chunk_sum(terms, (len(kinds), self.n, m))

    def _k_apply(self, X, ex=None):
        if ex is None:
            ex = self._exchange(X, ('ovov',))[0]
        if self.singlet:
            return 2.0 * self._coulomb(X) - ex
        return -ex

    def _tw(self, W):
        """T W, the MP1 amplitudes of each of this rank's tiles rebuilt from
        (kc|ld) on the device, summed over ranks (disjoint rows: exact)."""
        xp, op, nv, no = self.xp, self.op, self.nv, self.no
        L2 = self.res['L2']
        TW = xp.zeros_like(W)
        _, c_os, c_ss = self.scs
        for _, (k0, k1) in op.my_tiles:
            rows = slice(k0 * nv, k1 * nv)
            I = L2[:, rows].T @ L2
            T = xp.empty_like(I)
            self.k['t'](I, self.res['eo'], self.res['ev'], k0, nv, no, self.singlet,
                        c_os, c_ss, T)
            del I
            TW[rows] = T @ W
            del T
        return self._rank_sum(TW)

    def _m_part(self, Ug):
        """M U on the device, U (n, m) a device array: ee_ri_fold's apply
        without omegas, term for term."""
        op, xp, no, nv = self.op, self.xp, self.no, self.nv
        m = Ug.shape[1]
        out = self.delta[:, None] * Ug
        ex = self._exchange(Ug, ('oovv', 'ovov'))
        if self.singlet:
            out += 2.0 * self._coulomb(Ug) - ex[0]
        else:
            out += -ex[0]
        if op.rf is not None and self.singlet:
            out += 2.0 * self.dev.to_device(op.rf.apply(self.dev.to_host(Ug)))
        U3 = Ug.reshape(no, nv, m)
        out += ((self.xo @ Ug.reshape(no, nv * m)).reshape(no, nv, m)
                + xp.matmul(self.xvT, U3)).reshape(self.n, m)
        KU = self._k_apply(Ug, ex[1])
        del ex
        W = xp.concatenate([Ug, KU], axis=1)
        TW = self._tw(W)
        out -= 0.5 * (self._k_apply(xp.ascontiguousarray(TW[:, :m])) + TW[:, m:])
        return out

    # ---- doubles -------------------------------------------------------------

    def _dressed(self, xg):
        """Bt^P_kc = sum_i B_kiP x_ic - sum_a x_ka B_aPc, (naux, no nv), from a
        device column: this rank's chunks on the device, the rows of the
        others' gathered verbatim (ee_ri_fold.dressed)."""
        xp, op, no, nv = self.xp, self.op, self.no, self.nv
        x = xp.ascontiguousarray(xg).reshape(no, nv)
        Bt = xp.zeros((self.naux, self.n))
        for c in op.my_chunks:
            p0, p1 = op.chunks[c]
            pc = p1 - p0
            t = xp.matmul(self.res['BooP'][p0:p1], x)                     # [P, k, c]
            t -= (x @ self.res['bvv'][c].reshape(nv, -1)).reshape(no, pc, nv
                                                                   ).transpose(1, 0, 2)
            Bt[p0:p1] = t.reshape(pc, -1)
            del t
        if self.size == 1:
            return Bt
        host = self.dev.to_host(Bt)
        return self.dev.to_device(allgather_ranges(host, op.chunk_ranges, self.comm))

    def _pair(self, Bt, k0, k1):
        rows = slice(k0 * self.nv, k1 * self.nv)
        L2 = self.res['L2']
        return Bt[:, rows].T @ L2, L2[:, rows].T @ Bt

    def _back_oo(self, Gam, k0, k1):
        """sum_kP B_kjP Gam_kbP for Gam (kt nv, naux), (no nv,)."""
        xp, no, nv = self.xp, self.no, self.nv
        kt = k1 - k0
        GkPb = xp.ascontiguousarray(Gam.reshape(kt, nv, -1).transpose(0, 2, 1)
                                    ).reshape(-1, nv)
        Bjk = xp.ascontiguousarray(
            self.res['BooP'][:, k0:k1].transpose(2, 1, 0)).reshape(no, -1)  # [j, (k, P)]
        return (Bjk @ GkPb).reshape(-1)

    def _tile_images(self, Bt, k0, k1, nodes, derivative):
        """One tile at the frequencies `nodes`: (Gam (p, kt nv, naux), the B_oo
        half of the images (p, no nv)), on the device."""
        xp, nv, no = self.xp, self.nv, self.no
        H, HT = self._pair(Bt, k0, k1)
        G = xp.empty_like(H)
        self.k['gt'](H, HT, nv, no, self.singlet, *self.scs, G)
        del H, HT
        R = xp.empty_like(G)
        gams = xp.empty((len(nodes), (k1 - k0) * nv, self.naux))
        img = xp.empty((len(nodes), self.n))
        for q, w in enumerate(nodes):
            kern = self.k['r2'] if derivative[q] else self.k['r']
            kern(G, self.res['eo'], self.res['ev'], k0, nv, no, float(w), R)
            gams[q] = R @ self.res['L2'].T
            img[q] = self._back_oo(gams[q], k0, k1)
        return gams, img

    def _back_vv(self, gams, p):
        """-sum_cP Gam_kcP B_cPb for every tile's rows at p frequencies, gams
        {t: device (p, kt nv, naux)} of this rank's tiles, (p, no nv) on the
        device: per chunk and frequency one (no, nv pc) product, the chunks in
        chunk order. Over ranks each Gam slice travels to its chunk's owner
        (ee_ri_fold.back_vv's exchange)."""
        xp, op, no, nv = self.xp, self.op, self.no, self.nv
        if self.size == 1:
            got = {(t, c): gams[t][:, :, op.chunks[c][0]:op.chunks[c][1]]
                   for t in gams for c in op.my_chunks}
        else:
            got = self._exchange_gams(gams, p)
        terms = {}
        for c in op.my_chunks:
            p0, p1 = op.chunks[c]
            pc = p1 - p0
            Bc = self.res['bvv'][c].reshape(-1, nv)                    # [(a, P), b]
            t = xp.empty((p, self.n))
            Gc = xp.empty((no, nv * pc))
            for q in range(p):
                for tt, (k0, k1) in enumerate(op.tiles):
                    Gc[k0:k1] = got[tt, c][q].reshape(k1 - k0, nv * pc)
                t[q] = -(Gc @ Bc).reshape(-1)
            del Gc
            terms[c] = t
        return self._chunk_sum(terms, (p, self.n))

    def _exchange_gams(self, gams, p):
        """{(t, c): (p, kt nv, pc) device} for every tile and this rank's chunks:
        the slices of other ranks' tiles through the host (exchange_blocks)."""
        op, nv = self.op, self.nv
        size, rank = self.size, self.rank
        mine_of = [[c for c, o in enumerate(op.owners) if o == r] for r in range(size)]
        tiles_of = [list(range(r, len(op.tiles), size)) for r in range(size)]

        def width(t, c):
            return p * (op.tiles[t][1] - op.tiles[t][0]) * nv * (op.chunks[c][1] - op.chunks[c][0])

        host = {t: self.dev.to_host(g) for t, g in gams.items()}
        send = [np.concatenate([np.ravel(host[t][:, :, slice(*op.chunks[c])])
                                for t in tiles_of[rank] for c in mine_of[s]] or
                               [np.empty(0)]) for s in range(size)]
        shapes = [(sum(width(t, c) for t in tiles_of[r] for c in mine_of[rank]),)
                  for r in range(size)]
        recv = exchange_blocks(send, shapes, self.comm)
        got = {}
        for r in range(size):
            off = 0
            for t in tiles_of[r]:
                for c in op.my_chunks:
                    k0, k1 = op.tiles[t]
                    got[t, c] = self.dev.to_device(recv[r][off:off + width(t, c)].reshape(
                        p, (k1 - k0) * nv, op.chunks[c][1] - op.chunks[c][0]))
                    off += width(t, c)
        return got

    def _column_images(self, Bt, nodes, derivative):
        """F (p, n) of one column's dressed factor, nodes taken in groups of
        node_room."""
        xp, op = self.xp, self.op
        p = len(nodes)
        F = xp.empty((p, self.n))
        for g0 in range(0, p, self.node_room):
            g1 = min(p, g0 + self.node_room)
            parts, gams = [], {}
            for t, (k0, k1) in op.my_tiles:
                gams[t], img = self._tile_images(Bt, k0, k1, nodes[g0:g1],
                                                 derivative[g0:g1])
                parts.append((t, img))
            F[g0:g1] = self._tile_sum(parts, (g1 - g0, self.n))
            del parts
            F[g0:g1] += self._back_vv(gams, g1 - g0)
            del gams
        return F

    # ---- the products ----------------------------------------------------------

    def apply(self, U, omegas=None):
        """(A_eff U, |Y|^2) of ee_ri_fold's apply, U (n, m) host, contiguous;
        host arrays, one copy back."""
        xp, op, nv = self.xp, self.op, self.nv
        m = U.shape[1]
        Ug = self.dev.to_device(U)
        out = self._m_part(Ug)
        if omegas is None:
            return self.dev.to_host(out), np.zeros(m)
        omegas = np.broadcast_to(np.asarray(omegas, float), (m,))
        partials = []
        for j in range(m):
            Bt = self._dressed(Ug[:, j])
            parts, gams, sums = [], {}, []
            for t, (k0, k1) in op.my_tiles:
                H, HT = self._pair(Bt, k0, k1)
                N = xp.empty_like(H)
                self.k['n'](H, HT, self.res['eo'], self.res['ev'], k0, nv, self.no,
                            float(omegas[j]), self.singlet, *self.scs, N)
                sums.append(self._partials(N))
                G = N
                self.k['gt'](H, HT, nv, self.no, self.singlet, *self.scs, G)
                del H, HT
                R = xp.empty_like(G)
                self.k['r'](G, self.res['eo'], self.res['ev'], k0, nv, self.no,
                            float(omegas[j]), R)
                del G
                Gam = R @ self.res['L2'].T
                del R
                parts.append((t, self._back_oo(Gam, k0, k1)))
                gams[t] = Gam[None]
            del Bt
            out[:, j] += self._tile_sum(parts, (self.n,))
            out[:, j] += self._back_vv(gams, 1)[0]
            del gams
            partials.append(sums)
        return self._finish(out, partials)

    def _finish(self, out, partials):
        """One copy back: the result and every tile's block sums; |Y|^2 per
        column summed in tile order."""
        xp, op = self.xp, self.op
        lens = [[int(s.size) for s in col] for col in partials]
        flat = [s for col in partials for s in col]
        packed = xp.concatenate([out.reshape(-1)] + flat) if flat else out.reshape(-1)
        host = self.dev.to_host(packed, out=self.dev.pinned_empty(packed.shape))
        res = np.array(host[:out.size].reshape(out.shape))
        off, norms = out.size, np.zeros(len(partials))
        for j, col in enumerate(lens):
            vals = []
            for (t, _), size in zip(op.my_tiles, col):
                vals.append((t, math.fsum(host[off:off + size].tolist())))
                off += size
            norms[j] = self._ordered_floats(vals)
        return res, norms

    def images(self, U, nodes, derivative):
        """F (p, n, m) of ee_ri_fold's fold_images (without M U), host."""
        xp = self.xp
        m, p = U.shape[1], nodes.size
        Ug = self.dev.to_device(U)
        F = xp.empty((p, self.n, m))
        for j in range(m):
            Bt = self._dressed(Ug[:, j])
            F[:, :, j] = self._column_images(Bt, nodes, derivative)
            del Bt
        return np.array(self.dev.to_host(F, out=self.dev.pinned_empty(F.shape)))

    def doubles_dot(self, ur, wr, us, ws):
        """sum_K Y_K(ur, wr) Y_K(us, ws), ee_ri_fold's doubles_dot."""
        op, xp, nv = self.op, self.xp, self.nv
        same = ur is us or np.array_equal(ur, us)
        Br = self._dressed(self.dev.to_device(np.ascontiguousarray(ur, float).ravel()))
        Bs = Br if same else self._dressed(
            self.dev.to_device(np.ascontiguousarray(us, float).ravel()))
        sums = []
        for t, (k0, k1) in op.my_tiles:
            Hr, HTr = self._pair(Br, k0, k1)
            Hs, HTs = (Hr, HTr) if same else self._pair(Bs, k0, k1)
            O = xp.empty_like(Hr)
            self.k['o'](Hr, HTr, Hs, HTs, self.res['eo'], self.res['ev'], k0, nv, self.no,
                        float(wr), float(ws), self.singlet, *self.scs, O)
            sums.append(self._partials(O))
            del Hr, HTr, Hs, HTs, O
        lens = [int(s.size) for s in sums]
        host = self.dev.to_host(xp.concatenate(sums)) if sums else np.zeros(0)
        vals, off = [], 0
        for (t, _), size in zip(op.my_tiles, lens):
            vals.append((t, math.fsum(host[off:off + size].tolist())))
            off += size
        return self._ordered_floats(vals)


class _TileBackend:
    """DeviceFold.tile_backend: the members ee_relaxed_density._tile_terms
    reads, on the device's resident factors."""

    def __init__(self, fold):
        self.fold, self.xp = fold, fold.xp
        L2 = fold.res['L2']
        self.L = L2.T                                            # (no nv, naux)
        self.eo, self.ev = fold.res['eo'], fold.res['ev']
        self.einsum = fold.xp.einsum
        self.up, self.down = fold.dev.to_device, fold.dev.to_host

    def ints(self, k0, k1):
        """(kc|ld) of the tile's rows, (kt, nv, no, nv)."""
        f = self.fold
        L2 = f.res['L2']
        return (L2[:, k0 * f.nv:k1 * f.nv].T @ L2).reshape(k1 - k0, f.nv, f.no, f.nv)

    def pair(self, BtT, k0, k1):
        """(H, H^T) of the tile, each (kt, nv, no, nv) (ee_ri_fold.pair)."""
        f = self.fold
        H, HT = f._pair(BtT, k0, k1)
        shape = (k1 - k0, f.nv, f.no, f.nv)
        return H.reshape(shape), HT.reshape(shape)

    def dressed(self, yd):
        """Bt of a device column, (naux, no nv) (ee_ri_fold.dressed)."""
        return self.fold._dressed(yd)
