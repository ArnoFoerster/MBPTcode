"""The derivative of a one-particle operator's element between two folded
ADC(2) roots with respect to the roots' own eigenvectors, singles and
doubles, at fixed ground-state amplitudes: the right-hand side of each root's
response in the complete nuclear derivative of the element
(gradients.adc.ee_element_response).

THE ELEMENT. With gamma the alpha block of the ISR transition density of a
pair (l, r) (ee_ri_transition, its terms and names) and G an (no + nv) square
weight in the active orbitals,

    V = sum_pq G_pq gamma_pq(X_l, X_r) = X_l . b_l = X_r . b_r,

bilinear in the two full eigenvectors X = (x; Z, W), whose inner product is

    <X|X'> = 2 sum x x' + 2 [sum W W' + 2 sum Z Z'].

gamma of (r, l) is the transpose of gamma of (l, r), so b_r is the bra's
formula for the pair (r, l) and the weight G^T: everything below is written
for the bra n, its partner m and the weight G of that order.

THE SINGLES, dV/dx_n (r = T_s x and T_p = ts + p tau as in ee_ri_transition,
s_nm = s_n s_m, D_m v = (W_m + s_nm Z_m) v):

    -P_oo^T x_m + x_m P_vv^T                          through p1
    + T_{s_n} (rho + T_{s_n} sigma)                   ru, tru through r_n
    + [-G_oo^T (T_{s_m} r_m) + (T_{s_m} r_m) G_vv^T] / 2      tru
    + D_m (-2 G_ov + 2 T_{s_nm} G_vo^T)               ov_sd, vo_tsd
    - G_vo^T TU_vv(m) - TU_oo(m)^T G_vo^T             vo_tdv, vo_tdo

    rho = -G_oo r_m + r_m G_vv,  sigma = (-G_oo^T x_m + x_m G_vv^T) / 2
    P = dV/dp1: G itself, the MP2 blocks p0 against it, and the
    amplitude-amplitude terms, whose map from p1 to gamma is symmetric: the
    same contractions with G in the place of p1.

THE DOUBLES, on the tile (k c l d) of occupied rows k (M x_n A as in
ee_transition_adjoint):

    dV/dW = -2 G_oo^T x3 W_m + 2 G_vv x2 W_m + o (x) x_m
            + theta_oo^T x3 ts + theta_vv^T x2 ts
    dV/dZ = -4 s_nm G_oo^T x3 Z_m + 4 G_vv x2 Z_m + s_m o (x) x_m
            + 2 s_n theta_oo^T x3 tau + 2 theta_vv^T x2 tau
    o = 2 (T_{s_nm} G_ov - G_vo^T),  theta_vv = -G_ov^T x_m,
    theta_oo = -G_ov x_m^T.

They are not symmetric under the pair swap (k c) <-> (l d); every use below is
against a tensor that is, or symmetrizes the product. The vector b_n in the
space of the root is their projection: W antisymmetric in the two virtuals,
and for a singlet, whose W is Z - Z~ (Z~_kcld = Z_kdlc), the pair

    Q = Z' + W',  Z = (2 Q + Q~) / 3,  W = Z - Z~   (Z' = dV/dZ / 4, W' the
                                                    antisymmetrized dV/dW / 2)

which drops the quintet an Ms = 0 spin operator makes of a triplet.

WHAT IS RETURNED. The response needs the free doubles

    u = (omega_n - D)^-1 (b_n - V X_n)_doubles,

never held whole: `VectorAdjoint` carries what a fold reads of them, summed
over the tiles. With C the singles-doubles coupling of the secular matrix M,
y_n the root's unit singles and Y_n = (omega_n - D)^-1 C^T y_n its doubles at
unit singles:

    rhs      (b_n - V X_n)_singles + C u, in the unit-singles coordinates
    overlap  <Y_n|u>
    g_oo ... the derivative of u . dC^T y_n + u . dD Y_n with respect to the
             Fock matrix and the factors (the names of ee_pair_density
             .PairPieces)

The occupied Fock block of a tile's first slot meets Y_n of every other row,
rebuilt from the factors tile by tile. The tiles are passed once per weight,
its two sides together: the (no nv, naux) arrays that do not shrink with the
tile (the rows' own R_u L, the two running sums of each side, a tile's two
terms of each side and the chain's copy in flight: seven per side) are held
for two sides at a time, not for every weight's; the per-weight results kept
(GL, Xvv, Goo of each side) grow with the weights. A collective over the operators'
ranks, every rank returning the same bits (ee_ri_tiles.Pass,
ordered_chain_sum). ADC(2) only, no spin-component scaling.
"""
from typing import NamedTuple

import numpy as np

from src.Base.numerics.constants import EE_VECTOR_ADJOINT_TILE_ARRAYS
from src.Base.utils.parallel.mpi_grid import ordered_chain_sum, reduce_sum
from src.SingleReference.ADC.eeADC import ee_ri_transition as ert
from src.SingleReference.ADC.eeADC.ee_pair_density import PAIR_SCALE, tile_budget
from src.SingleReference.ADC.eeADC.ee_ri_tiles import (Pass, oo_contract, tile_amplitudes,
                                                       tile_doubles, tile_ranges, vv_contract)
from src.SingleReference.ADC.eeADC.ee_transition_adjoint import outer_rows, on_slot2, on_slot3
from src.SingleReference.ADC.eeADC.ee_utils import symmetrize
from src.SingleReference.common.df_amplitudes import doubles_denominator


class VectorAdjoint(NamedTuple):
    """One root's side of one weight (module docstring): value V, rhs (no nv,),
    overlap, and the free doubles' pieces g_oo, g_vv symmetric, GL (no nv,
    naux), Goo (no, no, naux), Xvv (no nv, naux) with y the root's singles
    (dE/dB^P_ab = sum_k y_ka Xvv[(k, b), P])."""
    value: float
    rhs: np.ndarray
    overlap: float
    g_oo: np.ndarray
    g_vv: np.ndarray
    GL: np.ndarray
    Goo: np.ndarray
    Xvv: np.ndarray


class _Side:
    """The small matrices of one weight for the bra n and its partner m."""

    def __init__(self, G, n, m, job, a):
        no = job.no
        self.n, self.m = n, m
        self.N, self.M = job.roots[n], job.roots[m]
        self.s = self.N.s * self.M.s
        self.Goo, self.Gvv = G[:no, :no], G[no:, no:]
        self.Gov, self.Gvo = G[:no, no:], G[no:, :no]
        x, r = self.M.x, a[('r', m)]
        self.rho = -self.Goo @ r + r @ self.Gvv
        self.sigma = 0.5 * (-self.Goo.T @ x + x @ self.Gvv.T)
        self.theta_vv = -self.Gov.T @ x
        self.theta_oo = -self.Gov @ x.T

    def p1_weights(self, a, tt):
        """(P_oo, P_vv) = dV/dp1 (module docstring)."""
        Goo, Gvv, Gov, Gvo = self.Goo, self.Gvv, self.Gov, self.Gvo
        p_oo, p_vv, p_ov = a['p0_oo'], a['p0_vv'], a['p0_ov']
        Poo = (Goo + 0.5 * (p_oo @ Goo + Goo @ p_oo) + tt['oo']
               + Gov @ p_ov.T + p_ov @ Gvo)
        Pvv = (Gvv - 0.5 * (p_vv @ Gvv + Gvv @ p_vv) + tt['vv']
               - p_ov.T @ Gov - Gvo @ p_ov)
        return Poo, Pvv

    def singles(self, a, b, tt, c, key):
        """dV/dx_n without its D_m term, which needs the partner's doubles."""
        x, trr = self.M.x, c[('rr', self.m)]
        Poo, Pvv = self.p1_weights(a, tt)
        Gvot = self.Gvo.T
        return (-Poo.T @ x + x @ Pvv.T + c[('ru', key)]
                - 0.5 * self.Goo.T @ trr + 0.5 * trr @ self.Gvv.T
                - Gvot @ b[('tu_vv', self.m)] - b[('tu_oo', self.m)].T @ Gvot)


def _amplitude_terms(job, sides):
    """{key: {'oo', 'vv'}}: the amplitude-amplitude part of dV/dp1 of every
    side, ee_ri_transition's contractions with the weight in the place of
    p1."""
    no, nv = job.no, job.nv
    acc = Pass(job.op, {(k, s): (d, d) for k in sides for s, d in (('oo', no), ('vv', nv))})
    for t, (k0, k1) in job.mine:
        tau, ts = _amplitudes(job.op, k0, k1)
        blocks = {}
        for k, w in sides.items():
            oo_v, vv_v, vv_o = ert.tt_terms(tau, ts, w.Goo, w.Gvv, w.s)
            blocks[k, 'oo'], blocks[k, 'vv'] = oo_v, vv_v + vv_o
        acc.add(t, blocks)
    tot = acc.total()
    tt_o = ert.pass_virtual_tiles(job, {k: (w.Goo, w.s) for k, w in sides.items()})
    return {k: {'oo': tot[k, 'oo'] + tt_o[k], 'vv': tot[k, 'vv']} for k in sides}


def _amplitudes(op, k0, k1):
    tau, ts = tile_amplitudes(op, k0, k1)
    return np.ascontiguousarray(tau), np.ascontiguousarray(ts)


def _swap_virtuals(A):
    return A.transpose(0, 3, 2, 1)


def _free_doubles(w, o, tau, ts, Zm, Wm, Zn, Wn, value, gap, k0, k1):
    """(Z, W) of u on one tile (module docstring), not symmetric in the pair;
    Zn, Wn the root's own doubles (its singles weight in), gap = omega_n - D."""
    M = w.M
    dW = -2.0 * on_slot3(w.Goo.T, Wm) + 2.0 * on_slot2(w.Gvv, Wm)
    dZ = -4.0 * w.s * on_slot3(w.Goo.T, Zm) + 4.0 * on_slot2(w.Gvv, Zm)
    ox = outer_rows(o, M.x, k0, k1)
    dW += ox + on_slot3(w.theta_oo.T, ts) + on_slot2(w.theta_vv.T, ts)
    dZ += M.s * ox + 2.0 * w.N.s * on_slot3(w.theta_oo.T, tau) + 2.0 * on_slot2(w.theta_vv.T, tau)
    del ox
    dW = 0.25 * (dW - _swap_virtuals(dW))
    dZ *= 0.25
    if w.N.s > 0:
        Q = dW + dZ
        dZ = (2.0 * Q + _swap_virtuals(Q)) / 3.0
        dW = dZ - _swap_virtuals(dZ)
    dZ -= value * Zn
    dW -= value * Wn
    dZ /= gap
    dW /= gap
    return dZ, dW


def vector_adjoint(roots, pair, weights, *, numerics):
    """{(n, e): VectorAdjoint} for both roots n of `pair` and every weight e:
    the derivative of V = sum G gamma with respect to root n's eigenvector,
    projected off that eigenvector and folded (module docstring).

    roots {key: (op, y, omega, t1)} as ee_ri_transition's; pair (l, r) two of
    its keys of any two spins; weights a list of (no + nv) square G in the
    operators' active orbitals; the tiles of `numerics`'s layout
    (ee_pair_density.tile_budget)."""
    tile_gb = tile_budget(numerics)
    l, r = pair = tuple(pair)
    job = ert.TransitionJob(roots, [pair], [], tile_gb)
    op, f, no, nv = job.op, job.f, job.no, job.nv
    if op.scs is not None:
        raise ValueError('the eigenvector adjoint is written for ADC(2), not a '
                         'spin-component scaled operator')
    a, b = ert.pass_amplitudes(job), ert.pass_doubles(job)
    sides = {}
    for e, G in enumerate(weights):
        G = np.asarray(G, float)
        sides[l, e] = _Side(G, l, r, job, a)
        sides[r, e] = _Side(G.T, r, l, job, a)
    # T products: T_s sigma first, then T_s (rho + T_s sigma) and the rest
    ts1 = ert.pass_t_products(job, {k: (w.sigma, w.N.s) for k, w in sides.items()})
    vec = {('rr', n): (a[('r', n)], job.roots[n].s) for n in pair}
    for k, w in sides.items():
        vec['ru', k] = (w.rho + ts1[k], w.N.s)
        vec['ov', k] = (w.Gov, w.s)
        vec['vo', k] = (w.Gvo.T, w.s)
    c = ert.pass_t_products(job, vec)
    tt = _amplitude_terms(job, sides)
    singles = {k: w.singles(a, b, tt[k], c, k) for k, w in sides.items()}
    outer = {k: 2.0 * (c['ov', k] - w.Gvo.T) for k, w in sides.items()}
    against = {k: 2.0 * (c['vo', k] - w.Gov) for k, w in sides.items()}
    values = {(n, e): v for e, v in enumerate(_values(job, pair, weights, a, b)) for n in pair}

    unit = {n: job.roots[n].y.reshape(no, nv) / np.linalg.norm(job.roots[n].y) for n in pair}
    dressed = {n: job.roots[n].op.dressed(job.roots[n].y) for n in pair}
    tiles = tile_ranges(no, 8.0 * nv * no * nv * EE_VECTOR_ADJOINT_TILE_ARRAYS, tile_gb,
                        job.ranks)
    out = {}
    for e in range(len(weights)):
        # one weight's two sides per pass over the tiles (module docstring)
        group = {k: sides[k] for k in ((l, e), (r, e))}
        out.update(_weight_pass(job, group, singles, outer, against, values, unit, dressed,
                                tiles))
    return out


def _weight_pass(job, sides, singles, outer, against, values, unit, dressed, tiles):
    """{key: VectorAdjoint} of the sides of one weight: the pass over the
    occupied tiles and the folds after it."""
    op, f, no, nv = job.op, job.f, job.no, job.nv
    keys = list(sides)
    small = Pass(op, {(k, name): shape for k in keys for name, shape in
                      (('oo', (no, no)), ('vv', (nv, nv)), ('d', (no, nv)), ('ovl', (1,)))})
    Gu = {k: np.zeros((no * nv, f.naux)) for k in keys}
    running = np.zeros((2 * len(keys), no * nv, f.naux))
    for m in range(-(-len(tiles) // job.ranks)):
        ids = list(range(m * job.ranks, min((m + 1) * job.ranks, len(tiles))))
        terms = {}
        for t in ids:
            if t % job.ranks != job.rank:
                continue
            terms[t - ids[0]], blk = _tile(job, sides, outer, against, values, unit, dressed,
                                           tiles, *tiles[t], Gu)
            small.add(t, blk)
        running = ordered_chain_sum(terms, [t % job.ranks for t in ids], op.comm, running)
        del terms
    tot = small.total()
    out = {}
    for i, k in enumerate(keys):
        reduce_sum(Gu[k], op.comm)
        n = k[0]
        root, y = job.roots[n], unit[n]
        # R_u L, the half on the tile's rows plus the half that reaches every row
        G = Gu[k] + running[2 * i]
        cu = _back(root.op, G)
        # dV/dx in the coordinates of the unit singles: x = v / sqrt 2
        b1 = (singles[k] + tot[k, 'd']) / np.sqrt(2.0)
        rhs = b1.ravel() - values[k] * np.sqrt(root.t1) * y.ravel() + cu
        out[k] = VectorAdjoint(
            values[k], rhs, float(tot[k, 'ovl'][0]), symmetrize(tot[k, 'oo']),
            symmetrize(tot[k, 'vv']), running[2 * i + 1],
            np.einsum('kcP,ic->kiP', G.reshape(no, nv, -1), y, optimize=True), -G)
    return out


def _values(job, pair, weights, a, b):
    """V of every weight, from the pair's own transition density."""
    l, r = pair
    vec = {('rr', k): (a[('r', k)], job.roots[k].s) for k in pair}
    slr = job.roots[l].s * job.roots[r].s
    for m, n in (pair, (r, l)):
        vec['tq', m, n] = (b[('q', m, n)], slr)
    c = ert.pass_t_products(job, vec)
    gamma = ert.assemble(ert.pair_terms(job, pair, a, b, c, ert.pass_virtual_tiles(job)),
                         job.no, job.nv)
    return [float(np.sum(np.asarray(G, float) * gamma)) for G in weights]


def _back(op, G):
    """C u: sum_kP B_kjP G_kbP - sum_cP G_jcP B_cbP of G (no nv, naux) held on
    every rank, (no nv,)."""
    nv = op.nv
    acc = Pass(op, {'oo': (op.no * nv,)})
    gams = {}
    for t, (k0, k1) in op.my_tiles:
        rows = np.ascontiguousarray(G[k0 * nv:k1 * nv])
        acc.add(t, {'oo': op.back_oo(rows, k0, k1)})
        gams[t] = rows[None]
    return acc.total()['oo'] + op.back_vv(gams, 1)[0]


def _tile(job, sides, outer, against, values, unit, dressed, tiles, k0, k1, Gu):
    """(terms (2 n_sides, no nv, naux) reaching every row: R_u L and R_u^T Bt;
    the small blocks) of one occupied tile; its own rows of R_u L go to Gu."""
    op, f, no, nv = job.op, job.f, job.no, job.nv
    kt, r0, r1 = k1 - k0, k0 * nv, k1 * nv
    L = f.L
    tau, ts = _amplitudes(op, k0, k1)

    def doubles(n, j0, j1):
        root = job.roots[n]
        return tile_doubles(root.op, dressed[n], j0, j1, root.omega,
                            np.sqrt(root.t1) * PAIR_SCALE, root.s)
    dbl = {n: doubles(n, k0, k1) for n in dressed}
    D = doubles_denominator(f.eo, f.ev, f.eo[k0:k1])
    term = np.zeros((2 * len(sides), no * nv, f.naux))
    blk, free = {}, {}
    for i, (key, w) in enumerate(sides.items()):
        Zm, Wm = dbl[w.m]
        Zn, Wn = dbl[w.n]
        d = np.zeros((no, nv))
        d[k0:k1] = ((Wm + w.s * Zm).reshape(kt * nv, -1) @ against[key].ravel()
                    ).reshape(kt, nv)
        blk[key, 'd'] = d
        Zu, Wu = _free_doubles(w, outer[key], tau, ts, Zm, Wm, Zn, Wn, values[key],
                               w.N.omega - D, k0, k1)
        # at unit singles of the root
        c = 1.0 / np.sqrt(w.N.t1)
        blk[key, 'ovl'] = 2.0 * c * np.array([np.sum(Wn * Wu) + 2.0 * np.sum(Zn * Zu)])
        # the weight R_u of dH, on its rows and through the pair swap
        R = (4.0 * PAIR_SCALE) * (Wu + Zu).reshape(kt * nv, -1)
        Rs = (4.0 * PAIR_SCALE) * (Wu + w.N.s * Zu).reshape(kt * nv, -1)
        Bt = np.ascontiguousarray(dressed[w.n][:, r0:r1].T) / np.linalg.norm(w.N.y)
        BtT = dressed[w.n].T / np.linalg.norm(w.N.y)
        Gu[key][r0:r1] += R @ L
        term[2 * i] += Rs.T @ L[r0:r1]
        term[2 * i + 1] += R.T @ Bt
        term[2 * i + 1][r0:r1] += Rs @ BtT
        del R, Rs
        # u . dD Y: the slots (l d) and c on the tile
        blk[key, 'oo'] = -2.0 * c * (oo_contract(Wu, Wn) + 2.0 * oo_contract(Zu, Zn))
        blk[key, 'vv'] = 2.0 * c * (
            vv_contract(Wu, Wn) + 2.0 * vv_contract(Zu, Zn)
            + np.einsum('kcla,kclb->ab', Wu, Wn, optimize=True)
            + 2.0 * np.einsum('kcla,kclb->ab', Zu, Zn, optimize=True))
        free[key] = (Zu, Wu, c)
    del tau, ts, D
    # the first occupied slot meets the root's doubles of every row
    for j0, j1 in tiles:
        far = dbl if (j0, j1) == (k0, k1) else {n: doubles(n, j0, j1) for n in dressed}
        for key, (Zu, Wu, c) in free.items():
            Zn, Wn = far[key[0]]
            blk[key, 'oo'][k0:k1, j0:j1] -= 2.0 * c * (
                np.einsum('kcld,jcld->kj', Wu, Wn, optimize=True)
                + 2.0 * np.einsum('kcld,jcld->kj', Zu, Zn, optimize=True))
        del far
    return term, blk
