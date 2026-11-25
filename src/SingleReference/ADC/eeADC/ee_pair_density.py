"""The interstate analogue of ee_relaxed_density: the derivative pieces of
the ADC(2) secular matrix between two folded roots of one spin channel,
the numerator of their derivative coupling.

THE ELEMENT. A folded root (y unit singles, omega, t1 its singles weight)
is the full ADC(2) eigenvector X = sqrt(t1) (y, z), z = (omega - D)^-1 C^T y
its doubles. Between two roots l and r of one channel, with the matrix M =
[[A, C], [C^T, D]] differentiated at fixed vectors,

    <l|dM|r> = sqrt(t1_l t1_r) T(l, r),
    T(l, r)  = y_l dA y_r + y_l dC z_r + z_l dC^T y_r + z_l dD z_r.

At l = r, T is dPhi of ee_relaxed_density at fixed omega, and t1 dPhi =
d omega: the pieces here reduce to a root's own.

THE SINGLES BLOCK. y_l dA y_r is a symmetric bilinear form of the two
vectors, so with sym(y_l y_r^T) = sum_j lambda_j z_j z_j^T (two terms, the
eigensystem of the pair in its span) it is sum_j lambda_j times the singles
part of Phi at z_j (`dense_pieces`, `tiled_pieces` with doubles=False). The
optical reaction field of singlets (Phi_LR) is part of A and comes with it,
one (lambda_j, Pieces) per term.

THE DOUBLES. The two roots sit at different omega, so their doubles are
taken each at its own: with H = C^T y the doubles' pair tensor (ee_ri_fold's)
and R its weight (ee_relaxed_density.doubles_weight at the root's omega),

    y_l dC z_r + z_l dC^T y_r = dH_l . R_r + R_l . dH_r,

H_l = Bt_l . L (Bt the singles-dressed factor), and z_l dD z_r the doubles'
Fock block between the two roots' (Z, W). The virtual-virtual factor
derivative is then a sum of two products y_k X_k, held stacked: `PairPieces`
y (m, nv) and Xvv (m nv, naux), dE/dB^P_ab = sum_k y_ka Xvv[(k, b), P] over
every stacked row k.

A collective over the operator's ranks on the tiled route, with the same
bits on every rank; the dense route is serial, every tensor whole.
"""
import numpy as np

from src.Base.numerics.constants import DF_FORCE_PAIR_TILE_ARRAYS, EE_RI_TILE_GB
from src.Base.numerics.numerics import numerics_or_default
from src.Base.utils.parallel.mpi_grid import ordered_chain_sum, reduce_sum
from src.SingleReference.ADC.eeADC import ee_relaxed_density as erd
from src.SingleReference.ADC.eeADC.ee_ri_tiles import (Pass, oo_contract, tile_ranges,
                                                       vv_contract)
from src.SingleReference.ADC.eeADC.ee_utils import symmetrize
from src.SingleReference.common.df_amplitudes import doubles_denominator, spin_weights

SWAP = erd.SWAP
PAIR_SCALE = 1.0 / (2.0 * np.sqrt(2.0))


class PairPieces:
    """dT/d(inputs) of one pair, active orbitals, at unit singles (times
    sqrt(t1_l t1_r) for the matrix element): g_oo, g_vv symmetric; GL (no nv,
    naux); Goo (no, no, naux); y (m, nv) and Xvv (m nv, naux) stacked
    (module docstring); lr [(lambda_j, Pieces_j)] the singles terms whose
    reaction-field weight lr and charges q a continuum reads (empty without
    one)."""

    def __init__(self, g_oo, g_vv, GL, Goo, y, Xvv, lr=()):
        self.g_oo, self.g_vv, self.GL, self.Goo = g_oo, g_vv, GL, Goo
        self.y, self.Xvv, self.lr = y, Xvv, list(lr)

    def scaled(self, c):
        """c times every piece (the lr weights included)."""
        return PairPieces(c * self.g_oo, c * self.g_vv, c * self.GL, c * self.Goo,
                          self.y, c * self.Xvv, [(c * w, p) for w, p in self.lr])


def polarize(yl, yr):
    """[(lambda_j, z_j)] with sym(yl yr^T) = sum_j lambda_j z_j z_j^T, z_j
    unit: the pair's eigensystem in its span (one term for parallel
    vectors)."""
    yl, yr = np.ravel(yl), np.ravel(yr)
    basis, _ = np.linalg.qr(np.column_stack([yl, yr]))
    bl, br = basis.T @ yl, basis.T @ yr
    small = 0.5 * (np.outer(bl, br) + np.outer(br, bl))
    lam, vec = np.linalg.eigh(small)
    top = max(float(np.abs(lam).max()), 1e-300)
    return [(float(lam[j]), basis @ vec[:, j]) for j in range(lam.size)
            if abs(lam[j]) > 1e-14 * top]


def _doubles_fock(left, right, singlet, scaling, tile=False):
    """The doubles' Fock derivative (oo, vv) between two roots, spin-summed,
    at unit singles (ee_relaxed_density._dense_dd with each root's own (Z,
    W)); left, right (H, H^T, w) of the rows held (on a tile, H^T the fold's,
    not the tile's transpose); not symmetrized."""
    c_os, c_ss = spin_weights(scaling)

    def zw(H, HT, w):
        if singlet:
            Z = PAIR_SCALE * w * (H + HT)
            return Z, Z - Z.transpose(erd.PAIR)
        S = H + HT
        return PAIR_SCALE * w * (H - HT), PAIR_SCALE * w * (S - S.transpose(erd.PAIR))
    (Zl, Wl), (Zr, Wr) = zw(*left), zw(*right)
    if tile:
        oo = -4.0 * (c_ss * oo_contract(Wl, Wr) + 2.0 * (c_os * oo_contract(Zl, Zr)))
        vv = 4.0 * (c_ss * vv_contract(Wl, Wr) + 2.0 * (c_os * vv_contract(Zl, Zr)))
        return oo, vv
    oo = -2.0 * (c_ss * np.einsum('kbia,kbja->ij', Wl, Wr)
                 + 2.0 * (c_os * np.einsum('kbia,kbja->ij', Zl, Zr)))
    vv = 2.0 * (c_ss * np.einsum('iajc,ibjc->ab', Wl, Wr)
                + 2.0 * (c_os * np.einsum('iajc,ibjc->ab', Zl, Zr)))
    return 2.0 * oo, 2.0 * vv


def dense_pair_doubles(inp, left, right, spin, scaling=None):
    """(g_oo, g_vv, GL, Goo, [(y_l, X_l), (y_r, X_r)]) of the doubles' part of
    T(l, r) (module docstring) from whole tensors; left, right (y, omega)."""
    eo, ev, L, Boo, Bvv = inp
    no, nv, naux = eo.size, ev.size, L.shape[2]
    singlet = spin == 'singlet'
    out = []
    for y, omega in (left, right):
        y = np.asarray(y, float).reshape(no, nv)
        R, H, w = erd.dense_doubles(L, Boo, Bvv, eo, ev, y, omega, singlet, scaling)
        Bt = np.einsum('kiP,ic->kcP', Boo, y) - np.einsum('ka,acP->kcP', y, Bvv)
        out.append((y, R, H, w, Bt))
    (yl, Rl, Hl, wl, Btl), (yr, Rr, Hr, wr, Btr) = out
    Gr = np.einsum('kcld,ldP->kcP', Rr, L)          # the coefficient of dBt_l
    Gl = np.einsum('kcld,ldP->kcP', Rl, L)
    GL = (np.einsum('kcld,kcP->ldP', Rr, Btl) + np.einsum('kcld,kcP->ldP', Rl, Btr))
    Goo = np.einsum('kcP,ic->kiP', Gr, yl) + np.einsum('kcP,ic->kiP', Gl, yr)
    oo, vv = _doubles_fock((Hl, Hl.transpose(SWAP), wl), (Hr, Hr.transpose(SWAP), wr),
                           singlet, scaling)
    return (oo, vv, GL.reshape(no * nv, naux), Goo,
            [(yl, -Gr.reshape(no * nv, naux)), (yr, -Gl.reshape(no * nv, naux))])


def tile_budget(numerics):
    """The RI tile of the Numerics layout (None: EE_RI_TILE_GB), GB."""
    tile = numerics_or_default(numerics).layout.tile_gb
    return EE_RI_TILE_GB if tile is None else tile


def tiled_pair_doubles(op, left, right, *, numerics):
    """dense_pair_doubles on the density-fitted tiles of `op`, every
    doubles-shaped tensor one occupied tile at a time (`tile_budget`); a
    collective over op's ranks, its GL term summed in tile order
    (tiled_pieces)."""
    tile_gb = tile_budget(numerics)
    f, no, nv, naux = op.f, op.no, op.nv, op.f.naux
    singlet = op.spin == 'singlet'
    comm = op.comm
    ranks = 1 if comm is None else comm.Get_size()
    rank = 0 if comm is None else comm.Get_rank()
    L = f.L
    roots = []
    for y, omega in (left, right):
        y = np.asarray(y, float).reshape(no, nv)
        BtT = op.dressed(y.ravel())
        roots.append((y, float(omega), BtT, np.ascontiguousarray(BtT.T)))
    tiles = tile_ranges(no, 8.0 * nv * no * nv * DF_FORCE_PAIR_TILE_ARRAYS, tile_gb,
                        ranks)
    fock = Pass(op, {'g_oo': (no, no), 'g_vv': (nv, nv)})
    rows = {'Goo': np.zeros((no, no, naux)), 'Xl': np.zeros((no * nv, naux)),
            'Xr': np.zeros((no * nv, naux))}
    running = np.zeros((no * nv, naux))
    for m in range(-(-len(tiles) // ranks)):
        ids = list(range(m * ranks, min((m + 1) * ranks, len(tiles))))
        terms = {}
        for t in ids:
            if t % ranks != rank:
                continue
            k0, k1 = tiles[t]
            terms[t - ids[0]], blk = _pair_tile(op, k0, k1, roots, rows, singlet)
            fock.add(t, blk)
        running = ordered_chain_sum(terms, [t % ranks for t in ids], comm, running)
        del terms
    tot = fock.total()
    for a in rows.values():
        reduce_sum(a, comm)
    (yl, *_), (yr, *_) = roots
    return (tot['g_oo'], tot['g_vv'], running, rows['Goo'],
            [(yl, rows['Xl']), (yr, rows['Xr'])])


def _pair_tile(op, k0, k1, roots, rows, singlet):
    """(term, blk) of one occupied tile of tiled_pair_doubles: its GL term,
    reaching every row, and its share of the Fock blocks; its own rows of Goo
    and the two X are added to rows."""
    f, no, nv, naux = op.f, op.no, op.nv, op.f.naux
    L = f.L
    kt = k1 - k0
    r0, r1 = k0 * nv, k1 * nv
    D = doubles_denominator(f.eo, f.ev, f.eo[k0:k1])
    parts = []
    for y, omega, BtT, BtR in roots:
        H, HT = op.pair(BtT, k0, k1)
        w = 1.0 / (omega - D)
        R = erd.doubles_weight(H, HT, w, singlet, op.scs)
        parts.append((H, HT, w, R.reshape(kt * nv, -1)))
        del R
    (Hl, HTl, wl, Rl), (Hr, HTr, wr, Rr) = parts
    (yl, _, _, BtRl), (yr, _, _, BtRr) = roots
    term = Rr.T @ BtRl[r0:r1]
    term += Rl.T @ BtRr[r0:r1]
    Gr = Rr @ L
    Gl = Rl @ L
    del Rl, Rr, parts
    rows['Goo'][k0:k1] += (np.einsum('kcP,ic->kiP', Gr.reshape(kt, nv, naux), yl,
                                     optimize=True)
                           + np.einsum('kcP,ic->kiP', Gl.reshape(kt, nv, naux), yr,
                                       optimize=True))
    rows['Xl'][r0:r1] -= Gr
    rows['Xr'][r0:r1] -= Gl
    del Gr, Gl
    oo, vv = _doubles_fock((Hl, HTl, wl), (Hr, HTr, wr), singlet, op.scs, tile=True)
    return term, {'g_oo': oo, 'g_vv': vv}


def pair_pieces(op, left, right, route='dense', *, numerics):
    """`PairPieces` of T(l, r) between two roots of `op` (one spin channel),
    left and right (y, omega), y unit: the singles block polarized
    (`polarize`) plus the doubles at each root's omega; route 'dense' (the
    serial reference, every tensor whole) or 'tiled' (a collective over op's
    ranks, on the tiles of `numerics`'s layout, `tile_budget`)."""
    if route not in ('dense', 'tiled'):
        raise ValueError(f"route={route!r}: 'dense' or 'tiled'")
    if op.level != 'adc2':
        raise ValueError(f'the interstate pieces are ADC(2)\'s, not {op.level!r}\'s')
    no, nv = op.no, op.nv
    if route == 'dense':
        inp = erd.dense_inputs(op)
        singles = lambda z: erd.dense_pieces(inp, z, 0.0, op.spin, rf=op.rf,
                                             scaling=op.scs, doubles=False)
        oo, vv, GL, Goo, stack = dense_pair_doubles(inp, left, right, op.spin, op.scs)
    else:
        tile_gb = tile_budget(numerics)
        singles = lambda z: erd.tiled_pieces(op, z, 0.0, tile_gb, doubles=False)
        oo, vv, GL, Goo, stack = tiled_pair_doubles(op, left, right, numerics=numerics)
    lr = []
    for lam, z in polarize(left[0], right[0]):
        pc = singles(z)
        oo = oo + lam * pc.g_oo
        vv = vv + lam * pc.g_vv
        GL = GL + lam * pc.GL
        Goo = Goo + lam * pc.Goo
        stack.append((pc.y, lam * pc.Xvv))
        if pc.lr is not None:
            lr.append((lam, pc))
    y = np.concatenate([np.asarray(s, float).reshape(-1, nv) for s, _ in stack])
    X = np.concatenate([x for _, x in stack])
    return PairPieces(symmetrize(oo), symmetrize(vv), GL, Goo, y, X, lr)
