"""The derivative of a one-particle operator's element between two folded
ADC(2) roots with respect to the ground state's amplitudes, at fixed ISR
eigenvectors: the amplitude part of the remainder D of the spin-vibronic sum
(properties.adc2_spin_vibronic).

THE ELEMENT. With gamma the alpha block of the ISR transition density of a
pair (l, r) (ee_ri_transition, its terms and names) and G an (no + nv)
square weight in the active orbitals,

    V = sum_pq G_pq gamma_pq(x, Z, W; tau, ts, t1_2),

x, Z, W the two roots' singles and doubles, held fixed, and tau = (kc|ld) / D,
ts = tau - tau(c <-> d), t1_2 the second-order singles (ee_ri_transition's
p0_ov), the amplitudes, which move with the orbitals and the factors.
Returned, as derivatives with respect to the Fock matrix and the RI factors
for the correlation force (df_correlation_force_tiled.FactoredDerivatives):

    tau, ts       Lambda = dV/dtau (ts carried into it), lambda = Lambda / D:
                  dV/dI = lambda (I = (kc|ld) = L_kc . L_ld, both factors),
                  dV/df through the denominators (the non-canonical amplitude
                  equation, df_amplitudes.amplitude_fock's four slots)
    t1_2          t1_2 (e_j - e_b) = sum_kP B_kjP G_kbP - sum_cP G_jcP B_cbP,
                  G = (ts + tau) L: with mu = dV/dt1_2 / (e_j - e_b),
                  dV/dG = Bt(mu) (ee_ri_fold.dressed), dV/dB_oo, dV/dB_vv
                  (factored as mu times -G), dV/df through e_j - e_b

THE TERMS (gamma's, with p1 the pair's singles density and r_n = T_n x_n,
T_p = ts + p tau): ru, tru (through r and T r), p0 (through the MP2 density
blocks and t1_2), tt (amplitude-amplitude with p1), and the ov/vo terms tsd,
tdv, tdo (amplitudes against the doubles); ss0, dd and sd hold no amplitude.
Each adjoint is the transpose of its forward contraction, written in the
tile layout (k c j d) with k the tile's occupied rows; M x_n A applies the
matrix M to index n of A. Every term's adjoint stays on the tile's rows
except oo_tt_o's, which contracts two amplitude rows with each other, and
the occupied slot of dV/df that reads another row of tau: both are summed
over every other tile in turn, its amplitudes rebuilt from the factors.

A collective over the operators' ranks, every rank returning the same bits:
rows a tile owns are exact under any sum, terms that reach every row are
summed in tile order (ordered_chain_sum), and the fold's forward passes are
ee_ri_transition's. ADC(2) only (no spin-component scaling).
"""
import numpy as np

from src.Base.numerics.constants import EE_TRANSITION_ADJOINT_TILE_ARRAYS
from src.Base.utils.parallel.mpi_grid import ordered_chain_sum, reduce_sum
from src.SingleReference.ADC.eeADC import ee_ri_transition as ert
from src.SingleReference.ADC.eeADC.ee_pair_density import tile_budget
from src.SingleReference.ADC.eeADC.ee_ri_tiles import (Pass, tile_amplitudes, tile_doubles,
                                                       tile_ranges)
from src.SingleReference.common.df_amplitudes import doubles_denominator


def on_slot1(M, A):
    return np.einsum('kj,jcld->kcld', M, A, optimize=True)


def on_slot2(M, A):
    return np.einsum('ab,kbjc->kajc', M, A, optimize=True)


def on_slot3(M, A):
    return np.einsum('ij,kbja->kbia', M, A, optimize=True)


def on_slot4(M, A):
    return np.einsum('ab,kcjb->kcja', M, A, optimize=True)


def outer_rows(rho, x, k0, k1):
    return rho[k0:k1, :, None, None] * x[None, None]


class _Weights:
    """The small matrices of one weight G (module docstring) for a pair."""

    def __init__(self, G, job, pair, a, b):
        no = job.no
        L, R = (job.roots[k] for k in pair)
        self.Goo, self.Gvv = G[:no, :no], G[no:, no:]
        self.Gov, self.Gvo = G[:no, no:], G[no:, :no]
        p1oo, p1vv = ert.singles_density(L, R)
        self.p1oo, self.p1vv = p1oo, p1vv
        q1oo, q1vv = ert.singles_density(R, L)
        rl, rr = a[('r', pair[0])], a[('r', pair[1])]
        Goo, Gvv, Gov, Gvo = self.Goo, self.Gvv, self.Gov, self.Gvo
        # the MP2 density blocks
        Poo = 0.5 * (p1oo.T @ Goo + Goo @ p1oo.T)
        Pvv = -0.5 * (p1vv.T @ Gvv + Gvv @ p1vv.T)
        Pov = (-Gov @ p1vv.T + p1oo.T @ Gov - Gvo.T @ q1vv.T + q1oo.T @ Gvo.T)
        self.Poo_s, self.Pvv_s = Poo + Poo.T, Pvv + Pvv.T
        d_ia = job.f.eo[:, None] - job.f.ev[None, :]
        self.mu = Pov / d_ia
        # ru and tru, per root n: Lambda_{T_n} += (rho_n + T_n sigma_n) x_n + sigma_n r_n
        self.rho = {pair[0]: -Goo @ rr + rr @ Gvv, pair[1]: -Goo.T @ rl + rl @ Gvv.T}
        self.sigma = {pair[0]: 0.5 * (-Goo.T @ R.x + R.x @ Gvv.T),
                      pair[1]: 0.5 * (-Goo @ L.x + L.x @ Gvv)}
        # tdv and tdo, per root m whose TU they read
        self.theta_vv = {pair[0]: -Gov.T @ R.x, pair[1]: -Gvo @ L.x}
        self.theta_oo = {pair[0]: -Gov @ R.x.T, pair[1]: -Gvo.T @ L.x.T}
        # tsd: the vectors the T of parity s_l s_r meets
        self.tsd = [(Gov, b[('q', pair[0], pair[1])]), (Gvo.T, b[('q', pair[1], pair[0])])]


def _local(w, job, pair, k0, k1, tau, ts, dbl, a, tsig):
    """(Lambda_tau, Lambda_ts) of the tile k0..k1-1 from every term but
    oo_tt_o (module docstring)."""
    l, r = pair
    slr = job.roots[l].s * job.roots[r].s
    Lt = np.zeros_like(tau)
    Ls = np.zeros_like(tau)

    def T(p, X):
        Ls[...] += X
        Lt[...] += p * X
    for n in pair:
        root = job.roots[n]
        T(root.s, outer_rows(w.rho[n] + tsig[n], root.x, k0, k1)
          + outer_rows(w.sigma[n], a[('r', n)], k0, k1))
    for Gs, q in w.tsd:
        T(slr, 2.0 * outer_rows(Gs, q, k0, k1))
    for m in pair:
        Z, W = dbl[m]
        sm = job.roots[m].s
        Ls += on_slot2(w.theta_vv[m], W) + on_slot3(w.theta_oo[m], W)
        Lt += 2.0 * on_slot2(w.theta_vv[m], Z) + 2.0 * sm * on_slot3(w.theta_oo[m], Z)
    # p0_oo, p0_vv
    Ls += -0.5 * on_slot3(w.Poo_s, ts) + 0.5 * on_slot2(w.Pvv_s, ts)
    Lt += -on_slot3(w.Poo_s, tau) + on_slot2(w.Pvv_s, tau)
    Goo, Gvv, p1oo, p1vv = w.Goo, w.Gvv, w.p1oo, w.p1vv
    # oo_tt_v
    Ls += on_slot3(Goo, on_slot2(p1vv, ts)) + on_slot2(p1vv.T, on_slot3(Goo.T, ts))
    Lt += (slr * (on_slot3(Goo, on_slot2(p1vv, tau)) + on_slot2(p1vv.T, on_slot3(Goo.T, tau)))
           + on_slot3(Goo, on_slot4(p1vv, tau)) + on_slot4(p1vv.T, on_slot3(Goo.T, tau)))
    # vv_tt_v
    Ls += -0.5 * (on_slot4(p1vv.T, on_slot2(Gvv, ts)) + on_slot2(Gvv.T, on_slot4(p1vv, ts)))
    Lt += -slr * (on_slot4(p1vv.T, on_slot2(Gvv, tau)) + on_slot2(Gvv.T, on_slot4(p1vv, tau)))
    # vv_tt_o
    Ls += on_slot4(Gvv, on_slot3(p1oo, ts)) + on_slot3(p1oo.T, on_slot4(Gvv.T, ts))
    Lt += (on_slot4(Gvv, on_slot3(p1oo, tau)) + on_slot3(p1oo.T, on_slot4(Gvv.T, tau))
           + slr * (on_slot2(Gvv, on_slot3(p1oo, tau)) + on_slot3(p1oo.T, on_slot2(Gvv.T, tau))))
    return Lt, Ls


def _amplitudes(op, k0, k1):
    tau, ts = tile_amplitudes(op, k0, k1)
    return np.ascontiguousarray(tau), np.ascontiguousarray(ts)


def amplitude_adjoint(roots, pair, weights, *, numerics):
    """[(g_oo, g_vv, GL, Goo, y, X)] per weight: the derivative of V = sum G
    gamma (module docstring) with respect to the Fock matrix (g_oo, g_vv,
    symmetric) and the fold's RI factors (GL (no nv, naux), Goo (no, no,
    naux), dV/dB^P_ab = sum_k y_ka X[(k, b), P]) through the amplitudes, at
    fixed roots. roots {key: (op, y, omega, t1)} as ee_ri_transition's, pair
    (l, r) two of its keys, weights a list of (no + nv) square G in the
    operators' active orbitals; the tiles of `numerics`'s layout
    (ee_pair_density.tile_budget)."""
    tile_gb = tile_budget(numerics)
    job = ert.TransitionJob(roots, [tuple(pair)], [], tile_gb)
    op, f, no, nv = job.op, job.f, job.no, job.nv
    if op.scs is not None:
        raise ValueError('the amplitude adjoint is written for ADC(2), not a '
                         'spin-component scaled operator')
    pair = tuple(pair)
    comm = op.comm
    a = ert.pass_amplitudes(job)
    b = ert.pass_doubles(job)
    ws = [_Weights(np.asarray(G, float), job, pair, a, b) for G in weights]
    tsigs = ert.pass_t_products(job, {(e, n): (w.sigma[n], job.roots[n].s)
                                       for e, w in enumerate(ws) for n in pair})
    gbar = [np.ascontiguousarray(op.dressed(w.mu).T) for w in ws]     # (no nv, naux)
    tiles = tile_ranges(no, 8.0 * nv * no * nv * (EE_TRANSITION_ADJOINT_TILE_ARRAYS
                                                  + 2 * len(ws)), tile_gb, job.ranks)
    mine = [(t, kk) for t, kk in enumerate(tiles) if t % job.ranks == job.rank]
    dressed = {k: job.roots[k].op.dressed(job.roots[k].y) for k in pair}
    L = f.L
    ne = len(ws)
    fock = Pass(op, {(e, s): (n, n) for e in range(ne) for s, n in (('oo', no), ('vv', nv))})
    rows = {('Goo', e): np.zeros((no, no, f.naux)) for e in range(ne)}
    G1 = np.zeros((no * nv, f.naux))
    running = np.zeros((ne, no * nv, f.naux))
    for m in range(-(-len(tiles) // job.ranks)):
        ids = list(range(m * job.ranks, min((m + 1) * job.ranks, len(tiles))))
        terms = {}
        for t in ids:
            if t % job.ranks != job.rank:
                continue
            k0, k1 = tiles[t]
            terms[t - ids[0]], blk = _tile(job, pair, ws, tsigs, gbar, dressed, a, tiles,
                                           k0, k1, rows, G1)
            fock.add(t, blk)
        running = ordered_chain_sum(terms, [t % job.ranks for t in ids], comm, running)
        del terms
    tot = fock.total()
    for arr in rows.values():
        reduce_sum(arr, comm)
    reduce_sum(G1, comm)
    out = []
    for e, w in enumerate(ws):
        t12 = a['p0_ov']
        g_oo = tot[(e, 'oo')] - w.mu @ t12.T
        g_vv = tot[(e, 'vv')] + t12.T @ w.mu
        out.append((0.5 * (g_oo + g_oo.T), 0.5 * (g_vv + g_vv.T), running[e],
                    rows[('Goo', e)], w.mu, -G1))
    return out


def _tile(job, pair, ws, tsigs, gbar, dressed, a, tiles, k0, k1, rows, G1):
    """(term (ne, no nv, naux) reaching every row, Fock blocks) of one
    occupied tile; its own rows of Goo and of G = (ts + tau) L go to rows and
    G1."""
    op, f, no, nv = job.op, job.f, job.no, job.nv
    L = f.L
    kt = k1 - k0
    r0, r1 = k0 * nv, k1 * nv
    tau, ts = _amplitudes(op, k0, k1)
    dbl = {}
    for n in pair:
        root = job.roots[n]
        dbl[n] = tile_doubles(root.op, dressed[n], k0, k1, root.omega,
                              np.sqrt(root.t1) / (2.0 * np.sqrt(2.0)), root.s)
    T1 = (ts + tau).reshape(kt * nv, -1)
    G = T1 @ L                                                # rows of the tile
    G1[r0:r1] = G
    slr = job.roots[pair[0]].s * job.roots[pair[1]].s
    lams, blk = [], {}
    for e, w in enumerate(ws):
        tsig = {n: tsigs[(e, n)] for n in pair}
        Lt, Ls = _local(w, job, pair, k0, k1, tau, ts, dbl, a, tsig)
        # t1_2 through G
        gl = (gbar[e][r0:r1] @ L.T).reshape(kt, nv, no, nv)
        Lt += gl
        Ls += gl
        del gl
        rows[('Goo', e)][k0:k1] += np.einsum('kbP,jb->kjP', G.reshape(kt, nv, -1), w.mu,
                                             optimize=True)
        lams.append([Lt, Ls, w])
    del dbl
    # oo_tt_o: two amplitude rows contracted with each other, every tile in turn
    for j0, j1 in tiles:
        tj, sj = (tau, ts) if (j0, j1) == (k0, k1) else _amplitudes(op, j0, j1)
        for Lt, Ls, w in lams:
            for X, Lx, wgt in ((sj, Ls, 1.0), (tj, Lt, 2.0 * slr)):
                Lx += -0.5 * wgt * (on_slot1(w.Goo[k0:k1, j0:j1], on_slot3(w.p1oo.T, X))
                                    + on_slot1(w.Goo.T[k0:k1, j0:j1], on_slot3(w.p1oo, X)))
        del tj, sj
    D = doubles_denominator(f.eo, f.ev, f.eo[k0:k1])
    term = np.zeros((len(ws), no * nv, f.naux))
    lam_all = []
    for e, (Lt, Ls, w) in enumerate(lams):
        lam = (Lt + Ls - Ls.transpose(0, 3, 2, 1)) / D
        lam2 = lam.reshape(kt * nv, -1)
        term[e, r0:r1] += lam2 @ L
        term[e] += lam2.T @ L[r0:r1]
        # t1_2's G = (ts + tau) L, its factor L
        term[e] += T1.T @ gbar[e][r0:r1]
        # dV/df: the occupied second slot and both virtual slots on this tile
        blk[(e, 'oo')] = np.einsum('lckd,lcjd->kj', lam, tau, optimize=True)
        blk[(e, 'vv')] = -(np.einsum('kcld,kbld->cb', lam, tau, optimize=True)
                           + np.einsum('kdlc,kdlb->cb', lam, tau, optimize=True))
        lam_all.append(lam)
    del lams
    # the occupied first slot reads tau of every row
    for j0, j1 in tiles:
        tj = tau if (j0, j1) == (k0, k1) else _amplitudes(op, j0, j1)[0]
        for e, lam in enumerate(lam_all):
            blk[(e, 'oo')][k0:k1, j0:j1] += np.einsum('kcld,jcld->kj', lam, tj, optimize=True)
        del tj
    return term, blk
