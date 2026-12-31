"""First and second nuclear derivatives of exchange-correlation grid
functionals on the moving Becke grid, contracted over the points as matrix
products.

Every exchange-correlation term a Hessian needs is a grid functional

    Phi(R) = sum_k w_k(R) G(u_k(R)),

u the density variables of one or two fixed AO matrices, (rho, grad rho) of
each, on the grid the energy was evaluated on. That grid moves with the atoms:
point k rides with its owner o at a fixed offset, and its weight is
w_k = vol_k P_o / sum_b P_b (Becke's partition with pyscf's radii adjustment).

One point's term depends on differences of positions alone, so it is
differentiated with the point held in space, where an AO moves with its own
atom only and a cell function with the two atoms of each pair, and the row of
the owner follows from translational invariance (`owner_rows`): minus the sum
of the others. The points are therefore taken owner by owner. With the point
held,

    d rho / dR_bc        = -2 sum_{m in b} (grad_c phi_m) (X phi)_m
    d2 rho / dR_bc dR_ef = 2 delta_be sum_{m in b} (grad_cf phi_m) (X phi)_m
                           + 2 sum_{m in b, n in e} (grad_c phi_m) X_mn
                                                    (grad_f phi_n)

and the last term, summed over the points first, is a matrix product of AO
values. No array holds points x orbitals x directions: a second derivative
costs a few AO matrix products per tile, npts nao^2, and an AO matrix
derivative one per direction, the directions dealt over the threads, each on
its own matrix. The functional's own derivatives come from libxc (to third
order where a kernel is differentiated twice).

With the AO densities held fixed:

    energy(D)                    sum w e_xc[D]                 E_xc
    potential(g, D)              sum w v_i[D] rho_i[g]         Tr[g v_xc[D]]
    potential_matrix_derivative  d v_xc[D] / dR                (AO matrices)
    kernel_matrix_derivative     d (f_xc[D] g) / dR            (AO matrices)
    KernelCurvature              d (f_xc[D] g) / dD . h        (AO matrix)

the first two to second order. Restricted densities, LDA and GGA.
"""
import numpy as np
from pyscf.dft import numint

from src.Base.numerics.constants import (BYTES_PER_GB, XC_DERIVATIVE_TILE,
                                         XC_DERIVATIVE_TILE_GB)
from src.Base.utils.parallel.threads import (blas_single_threaded,
                                             openmp_threads, row_map)
from src.gradients.skeleton_tiles import becke_adjustment

# pyscf's eval_ao component order up to third derivatives
_ORDER = [()] + [(i,) for i in range(3)]
_ORDER += [(i, j) for i in range(3) for j in range(i, 3)]
_ORDER += [(i, j, k) for i in range(3) for j in range(i, 3)
           for k in range(j, 3)]
_COMP = {idx: n for n, idx in enumerate(_ORDER)}


def comp(*idx):
    """Position of the derivative grad_idx phi in pyscf's eval_ao output."""
    return _COMP[tuple(sorted(idx))]


# ---------------------------------------------------------------------------
# the points' motion
# ---------------------------------------------------------------------------

def owner_rows(x, owner):
    """x (natm, ...), derivatives with the points held in space, made those of
    points riding with `owner`, in place."""
    x[owner] = 0.0
    x[owner] = -x.sum(axis=0)
    return x


def owner_rows_twice(h, owner):
    """`owner_rows` on both atoms of a held second derivative
    (natm, 3, natm, 3)."""
    owner_rows(h, owner)
    owner_rows(h.transpose(2, 3, 0, 1), owner)
    return h


class BeckeWeights:
    """The logarithmic derivatives of w_k = vol_k P_o / sum_b P_b at points
    held in space, and the sum over the points of its second derivatives.

    P_a = prod_{j != a} s(nu_aj), s(nu) = [1 - p(p(p(nu)))] / 2,
    p(x) = (3 x - x^3) / 2, nu = mu + a (1 - mu^2), mu_aj = (r_a - r_j) / R_aj,
    r_a the distance from the point to atom a: the pair's factor moves with
    atoms a and j alone. With q_a = P_a / sum_b P_b and L_a = ln P_a,

        (ln w)^x  = L_o^x - z^x,   z^x = sum_a q_a L_a^x
        w^xy / w  = (ln w)^x (ln w)^y + L_o^xy
                    - sum_a q_a (L_a^xy + L_a^x L_a^y) + z^x z^y."""

    def __init__(self, mol, coords, owner, adjust):
        natm, n = mol.natm, len(coords)
        self.natm, self.owner = natm, owner
        R = mol.atom_coords()
        d = coords[:, None, :] - R[None]
        self.r = np.linalg.norm(d, axis=2)
        self.unit = d / self.r[:, :, None]
        self.pairs = [(i, j) for i in range(natm) for j in range(i)]
        P = np.ones((natm, n))
        L = np.zeros((n, natm, natm, 3))
        self.pair_data = []
        for i, j in self.pairs:
            e = R[i] - R[j]
            Rij = np.linalg.norm(e)
            e = e / Rij
            mu = (self.r[:, i] - self.r[:, j]) / Rij
            nu = mu + adjust[i, j] * (1.0 - mu * mu)
            nu1, nu2 = 1.0 - 2.0 * adjust[i, j] * mu, -2.0 * adjust[i, j]
            f, f1, f2 = _becke_step(nu)
            f2 = f2 * nu1 * nu1 + f1 * nu2
            f1 = f1 * nu1
            both = []
            for a, sign in ((i, -1.0), (j, 1.0)):
                s = 0.5 * (1.0 + sign * f)
                P[a] *= s
                inv = np.divide(1.0, s, out=np.zeros_like(s), where=s > 0.0)
                l1 = 0.5 * sign * f1 * inv
                both.append((l1, 0.5 * sign * f2 * inv - l1 * l1))
            # d mu / dR_i and d mu / dR_j
            mi = -(self.unit[:, i] + mu[:, None] * e) / Rij
            mj = (self.unit[:, j] + mu[:, None] * e) / Rij
            for a, (l1, _) in zip((i, j), both):
                L[:, a, i] += l1[:, None] * mi
                L[:, a, j] += l1[:, None] * mj
            self.pair_data.append((mu, e, Rij, mi, mj, both))
        self.L = L
        self.q = (P / P.sum(axis=0)).T                       # (n, natm)
        self.z = np.einsum('ka,kabc->kbc', self.q, L)
        self.log = L[:, owner] - self.z                      # (n, natm, 3)

    def second(self, wG):
        """(natm, 3, natm, 3): sum_k wG_k (w_k^xy / w_k), points held."""
        natm, D = self.natm, 3 * self.natm
        n = len(wG)
        out = np.zeros((natm, 3, natm, 3))
        beta = -self.q * wG[:, None]
        beta[:, self.owner] += wG
        eye = np.eye(3)
        for (i, j), (mu, e, Rij, mi, mj, both) in zip(self.pairs,
                                                      self.pair_data):
            c1 = beta[:, i] * both[0][0] + beta[:, j] * both[1][0]
            c2 = beta[:, i] * both[0][1] + beta[:, j] * both[1][1]
            ii = (mi * c2[:, None]).T @ mi
            jj = (mj * c2[:, None]).T @ mj
            ij = (mi * c2[:, None]).T @ mj
            # sum_k c1 mu^xy
            ui, uj = self.unit[:, i], self.unit[:, j]
            turn = c1 @ mu * (3.0 * np.outer(e, e) - eye) / Rij ** 2
            si, sj = (np.outer(c1 @ u, e) / Rij ** 2 for u in (ui, uj))
            ci, cj = c1 / self.r[:, i], c1 / self.r[:, j]
            ii += ((ci.sum() * eye - (ui * ci[:, None]).T @ ui) / Rij
                   + si + si.T + turn)
            jj += (-(cj.sum() * eye - (uj * cj[:, None]).T @ uj) / Rij
                   + sj + sj.T + turn)
            ij -= si + sj.T + turn
            out[i, :, i] += ii
            out[j, :, j] += jj
            out[i, :, j] += ij
            out[j, :, i] += ij.T
        out = out.reshape(D, D)
        L = self.L.reshape(n * natm, D)
        out -= (L * (self.q * wG[:, None]).reshape(-1, 1)).T @ L
        for x in (self.z.reshape(n, D), self.log.reshape(n, D)):
            out += (x * wG[:, None]).T @ x
        return out.reshape(natm, 3, natm, 3)


def _becke_step(nu):
    """p(p(p(nu))) and its first two derivatives, p(x) = (3 x - x^3) / 2."""
    f, f1, f2 = nu, np.ones_like(nu), np.zeros_like(nu)
    for _ in range(3):
        g1 = 1.5 * (1.0 - f * f)
        f, f1, f2 = (0.5 * (3.0 - f * f) * f, g1 * f1,
                     g1 * f2 - 3.0 * f * f1 * f1)
    return f, f1, f2


# ---------------------------------------------------------------------------
# a tile of points of one owner
# ---------------------------------------------------------------------------

def _kept_points(grids):
    """(coords, weights, owner) of the grid's real points: padding and
    zero-weight points carry nothing, derivatives included."""
    if grids.coords is None:
        grids.build()
    owner = getattr(grids, 'atm_idx', None)
    if owner is None:
        raise RuntimeError("the grid does not record each point's atom "
                           "(pyscf's Grids.atm_idx), which the points' motion "
                           "needs")
    keep = (owner >= 0) & (grids.weights != 0.0)
    return grids.coords[keep], grids.weights[keep], owner[keep]


def point_tile(mol, deriv, budget_gb=XC_DERIVATIVE_TILE_GB):
    """Points per tile: XC_DERIVATIVE_TILE, fewer where the AO derivatives or
    the cell functions' gradients would pass the budget."""
    per_point = 8 * (2 * _components(deriv) * mol.nao
                     + 9 * mol.natm ** 2)
    return int(max(1, min(XC_DERIVATIVE_TILE,
                          budget_gb * BYTES_PER_GB // per_point)))


def _components(deriv):
    return (deriv + 1) * (deriv + 2) * (deriv + 3) // 6


class Tile:
    """Points of one owner: AO values and derivatives, the weights and their
    logarithmic derivatives (`becke`, None on a grid that stands still)."""

    def __init__(self, mol, coords, weights, owner, adjust, deriv, moving):
        self.natm, self.owner, self.w = mol.natm, owner, weights
        self.moving = moving
        self.ao = numint.eval_ao(mol, coords, deriv=deriv)
        if deriv == 0:
            self.ao = self.ao[None]
        self.starts = np.array([s[2] for s in mol.aoslice_by_atom()])
        self.slices = [slice(s[2], s[3]) for s in mol.aoslice_by_atom()]
        self.becke = (BeckeWeights(mol, coords, owner, adjust) if moving
                      else None)

    def by_atom(self, a, b, k):
        """(points of the slice k, natm): sum_{m in atom} a_km b_km."""
        a, b = a[k], b[k]
        return np.stack([np.einsum('km,km->k', a[:, s], b[:, s])
                         for s in self.slices], axis=1)

    def settled(self, x):
        """A held first derivative (natm, ...) as the grid moves."""
        return owner_rows(x, self.owner) if self.moving else x

    def settled_twice(self, h):
        return owner_rows_twice(h, self.owner) if self.moving else h


class Density:
    """The variables u = [rho, (grad rho)_i] of one symmetric AO matrix X on a
    tile, their held first derivatives and the contraction of their second
    ones."""

    def __init__(self, tile, X, xctype, first=True):
        self.tile, self.X = tile, X
        self.nvar = 1 if xctype == 'LDA' else 4
        ao = tile.ao
        # (phi X), and (grad_i phi X) where a gradient's motion reads them
        self.t = [ao[0] @ X]
        self.u = [np.einsum('km,km->k', ao[0], self.t[0])]
        for i in range(self.nvar - 1):
            self.u.append(2.0 * np.einsum('km,km->k', ao[comp(i)], self.t[0]))
            if first:
                self.t.append(ao[comp(i)] @ X)
        self.g = self._first() if first else None

    def _first(self):
        """(nvar, n, natm, 3): d u / dR, points held."""
        t, ao = self.tile, self.tile.ao
        n = len(t.w)
        out = np.empty((self.nvar, n, t.natm, 3))

        def rows(p, q):
            k = slice(p, q)
            for c in range(3):
                out[0, k, :, c] = -2.0 * t.by_atom(ao[comp(c)], self.t[0], k)
                for i in range(self.nvar - 1):
                    out[i + 1, k, :, c] = -2.0 * (
                        t.by_atom(ao[comp(i, c)], self.t[0], k)
                        + t.by_atom(ao[comp(c)], self.t[i + 1], k))
        row_map(rows, n, openmp_threads())
        return out

    def second(self, c):
        """(natm, 3, natm, 3): sum_k sum_i c[i]_k d2 u_i / dR dR, points
        held."""
        t, ao, grads = self.tile, self.tile.ao, range(self.nvar - 1)
        natm = t.natm
        out = np.zeros((natm, 3, natm, 3))
        # one AO differentiated twice
        lead = c[0][:, None] * self.t[0]
        for i in grads:
            lead += c[i + 1][:, None] * self.t[i + 1]
        for x in range(3):
            for y in range(x, 3):
                s = np.einsum('km,km->m', ao[comp(x, y)], lead)
                for i in grads:
                    s += np.einsum('k,km,km->m', c[i + 1], ao[comp(i, x, y)],
                                   self.t[0])
                per_atom = 2.0 * np.add.reduceat(s, t.starts)
                for a in range(natm):
                    out[a, x, a, y] += per_atom[a]
                    if x != y:
                        out[a, y, a, x] += per_atom[a]
        # each AO differentiated once
        half = np.empty((natm, 3, natm, 3))
        for y in range(3):
            right = 0.5 * c[0][:, None] * ao[comp(y)]
            for i in grads:
                right += c[i + 1][:, None] * ao[comp(i, y)]
            for x in range(3):
                pair = self.X * (ao[comp(x)].T @ right)
                half[:, x, :, y] = np.add.reduceat(
                    np.add.reduceat(pair, t.starts, axis=0), t.starts, axis=1)
        return out + 2.0 * (half + half.transpose(2, 3, 0, 1))


def _check(ni, xc_code):
    xctype = ni._xc_type(xc_code)
    if xctype not in ('LDA', 'GGA'):
        raise NotImplementedError(
            f'grid derivatives for a {xctype} functional')
    return xctype


def _tiles(mol, grids, deriv, moving):
    """The grid's `Tile`s, owner by owner."""
    adjust = becke_adjustment(mol, grids) if moving else None
    coords, weights, owner = _kept_points(grids)
    step = point_tile(mol, deriv)
    for a in range(mol.natm):
        mine = np.flatnonzero(owner == a)
        for p in range(0, len(mine), step):
            k = mine[p:p + step]
            yield Tile(mol, coords[k], weights[k], a, adjust, deriv, moving)


def _xc(ni, xc_code, u, xctype, deriv):
    """libxc's derivatives in pyscf's 'eff' layout, shaped (nvar,)*k + (n,);
    the first entry the energy per volume."""
    nvar, n = len(u), len(u[0])
    out = ni.eval_xc_eff(xc_code, u[0] if xctype == 'LDA' else np.array(u),
                         deriv=deriv, xctype=xctype, spin=0)
    return [np.asarray(out[0]) * u[0]] + [
        np.reshape(out[k], (nvar,) * k + (n,)) for k in range(1, deriv + 1)]


# ---------------------------------------------------------------------------
# scalars to second order
# ---------------------------------------------------------------------------

def _accumulate(tile, densities, G0, G1, G2, grad, hess):
    """Add one tile's sum_k w_k G(u_k) to (grad, hess): G0 (n,), G1 (m, n) and
    G2 (m, m, n) the function and its derivatives in the m variables of
    `densities`, in order."""
    natm, n, w = tile.natm, len(tile.w), tile.w
    D = 3 * natm
    ug = np.concatenate([d.g for d in densities]).reshape(-1, n, D)
    G_x = np.einsum('ik,ikd->kd', G1, ug)
    g = w @ G_x
    h = np.zeros((D, D))
    for i in range(len(ug)):
        h += ug[i].T @ (w[:, None] * np.einsum('jk,jkd->kd', G2[i], ug))
    h = h.reshape(natm, 3, natm, 3)
    at = 0
    for d in densities:
        h += d.second(w * G1[at:at + d.nvar])
        at += d.nvar
    if tile.moving:
        lw = tile.becke.log.reshape(n, D)
        g = g + (w * G0) @ lw
        cross = (lw * w[:, None]).T @ G_x
        h += (cross + cross.T).reshape(natm, 3, natm, 3)
        h += tile.becke.second(w * G0)
    grad += tile.settled(g.reshape(natm, 3))
    hess += tile.settled_twice(h)


def _zeros(natm):
    return np.zeros((natm, 3)), np.zeros((natm, 3, natm, 3))


def energy(mol, grids, ni, xc_code, D, moving=True):
    """(gradient (natm, 3), Hessian (natm, natm, 3, 3)) of E_xc[D], D held,
    the grid moving with the atoms (moving=False: held, pyscf's Hessian's)."""
    xctype = _check(ni, xc_code)
    grad, hess = _zeros(mol.natm)
    for t in _tiles(mol, grids, 2 if xctype == 'LDA' else 3, moving):
        rho = Density(t, D, xctype)
        e, v, f = _xc(ni, xc_code, rho.u, xctype, 2)
        _accumulate(t, [rho], e, v, f, grad, hess)
    return grad, hess.transpose(0, 2, 1, 3)


def potential(mol, grids, ni, xc_code, g_ao, D):
    """(gradient, Hessian) of Tr[g v_xc[D]] = sum w v_i[D] rho_i[g], g and D
    held, the grid moving with the atoms."""
    xctype = _check(ni, xc_code)
    grad, hess = _zeros(mol.natm)
    for t in _tiles(mol, grids, 2 if xctype == 'LDA' else 3, True):
        rho, r = Density(t, D, xctype), Density(t, g_ao, xctype)
        _, v, f, k = _xc(ni, xc_code, rho.u, xctype, 3)
        m, u = rho.nvar, np.array(r.u)
        G2 = np.zeros((2 * m, 2 * m, len(t.w)))
        G2[:m, :m] = np.einsum('ijlk,lk->ijk', k, u)
        G2[:m, m:] = G2[m:, :m] = f
        G1 = np.concatenate([np.einsum('ijk,jk->ik', f, u), v])
        _accumulate(t, [rho, r], np.einsum('ik,ik->k', v, u), G1, G2, grad,
                    hess)
    return grad, hess.transpose(0, 2, 1, 3)


# ---------------------------------------------------------------------------
# AO matrices to first order
# ---------------------------------------------------------------------------

def _add_matrix_derivative(tile, c, c_x, out):
    """Add d/dR of sum_k c_j(k) B^j_mn(k) to out (natm, 3, nao, nao):
    B^0 = phi_m phi_n and, for a GGA, B^i = grad_i phi_m phi_n + phi_m grad_i
    phi_n; c (nvar, n) with the weights in, c_x (nvar, n, natm, 3) its held
    first derivative."""
    ao, natm, nvar = tile.ao, tile.natm, len(c)
    nao = out.shape[-1]
    # with the points held, the AOs of atom b move: minus rows b of z[x],
    # and their transpose
    mixed = c[0][:, None] * ao[0]
    for i in range(nvar - 1):
        mixed += c[i + 1][:, None] * ao[comp(i)]
    z = np.empty((3, nao, nao))
    for x in range(3):
        z[x] = ao[comp(x)].T @ mixed
        if nvar > 1:
            second = sum(c[i + 1][:, None] * ao[comp(i, x)]
                         for i in range(nvar - 1))
            z[x] += second.T @ ao[0]
    # the owner's row follows by translational invariance, below
    rows = [(b, x) for b in range(natm) for x in range(3)
            if not (tile.moving and b == tile.owner)]
    held = {}

    def directions(p, q):
        for b, x in rows[p:q]:
            a = 0.5 * c_x[0, :, b, x, None] * ao[0]
            for i in range(nvar - 1):
                a += c_x[i + 1, :, b, x, None] * ao[comp(i)]
            m = a.T @ ao[0]
            s = tile.slices[b]
            m[s] -= z[x][s]
            held[b, x] = m + m.T

    with blas_single_threaded():
        row_map(directions, len(rows), openmp_threads())
    for b, x in rows:
        m = held.pop((b, x))
        out[b, x] += m
        if tile.moving:
            out[tile.owner, x] -= m


def _coefficients(tile, F0, F_x):
    """w F and its held derivative of F (nvar, n), F_x (nvar, n, natm, 3)."""
    c_x = tile.w[None, :, None, None] * F_x
    c = tile.w * F0
    if tile.moving:
        c_x += c[:, :, None, None] * tile.becke.log[None]
    return c, c_x


def potential_matrix_derivative(mol, grids, ni, xc_code, D, moving=True):
    """(natm, 3, nao, nao): d v_xc[D]_mn / dR with D held, the grid moving
    with the atoms (moving=False: held). The exchange-correlation part of the
    skeleton Fock derivative."""
    xctype = _check(ni, xc_code)
    out = np.zeros((mol.natm, 3, mol.nao, mol.nao))
    for t in _tiles(mol, grids, 1 if xctype == 'LDA' else 2, moving):
        rho = Density(t, D, xctype)
        _, v, f = _xc(ni, xc_code, rho.u, xctype, 2)
        c = _coefficients(t, v, np.einsum('ijk,jkbx->ikbx', f, rho.g))
        _add_matrix_derivative(t, *c, out)
    return out


def kernel_matrix_derivative(mol, grids, ni, xc_code, g_ao, D):
    """(natm, 3, nao, nao): d (f_xc[D] g)_mn / dR with g and D held, the grid
    moving: the skeleton of the response kernel applied to g. Its trace with a
    matrix h is d Tr[g f_xc[D] h] / dR."""
    xctype = _check(ni, xc_code)
    out = np.zeros((mol.natm, 3, mol.nao, mol.nao))
    for t in _tiles(mol, grids, 1 if xctype == 'LDA' else 2, True):
        rho, r = Density(t, D, xctype), Density(t, g_ao, xctype)
        _, _, f, k = _xc(ni, xc_code, rho.u, xctype, 3)
        u = np.array(r.u)
        c = _coefficients(
            t, np.einsum('ijk,jk->ik', f, u),
            np.einsum('ijk,jkbx->ikbx', np.einsum('ijlk,lk->ijk', k, u), rho.g)
            + np.einsum('ijk,jkbx->ikbx', f, r.g))
        _add_matrix_derivative(t, *c, out)
    return out


class KernelCurvature:
    """h -> sum_k w k_ijl[D] rho_i[g] rho_j[h] B^l_mn, the change of f_xc[D] g
    when D moves along h: pyscf's kernel contraction with the third derivative
    already applied to g."""

    def __init__(self, mol, grids, ni, xc_code, g_ao, D):
        xctype = _check(ni, xc_code)
        self.mol, self.grids, self.ni, self.xc = mol, grids, ni, xc_code
        self.D = D
        if grids.coords is None:
            grids.build()
        nvar, n = (1 if xctype == 'LDA' else 4), len(grids.weights)
        step = point_tile(mol, 1)
        self.kernel = np.empty((nvar, nvar, n))
        for p in range(0, n, step):
            k = slice(p, p + step)
            t = Tile(mol, grids.coords[k], grids.weights[k], None, None,
                     0 if xctype == 'LDA' else 1, False)
            rho, r = (Density(t, X, xctype, first=False) for X in (D, g_ao))
            third = _xc(ni, xc_code, rho.u, xctype, 3)[3]
            self.kernel[:, :, k] = np.einsum('ijlk,lk->ijk', third,
                                             np.array(r.u))

    def __call__(self, h_ao):
        return self.ni.nr_rks_fxc(self.mol, self.grids, self.xc, self.D, h_ao,
                                  hermi=1, fxc=self.kernel)
