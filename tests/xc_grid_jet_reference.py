"""Exact first and second nuclear derivatives of exchange-correlation grid
functionals on the moving Becke grid, by second-order jets carried point by
point: the reference `gradients.xc_grid_derivatives` is tested against, slow
and memory bound.

Every exchange-correlation term a Hessian needs is a grid functional

    Phi(R) = sum_k w_k(R) f(rho_k(R), ...)

on the grid the energy was evaluated on, which moves with the atoms: point k
rides with its owner o(k) at a fixed offset, and its weight is
w_k = vol_k P_o(r_k) / sum_b P_b(r_k) (Becke's partition with the radii
adjustment pyscf uses). An AO centred on atom a, evaluated at point k, sees
only the difference R_o(k) - R_a, so

    d phi / dR_(b,c)            = (grad_c phi) s_b,           s_b = d_(b,o) - d_(b,a)
    d2 phi / dR_(b,c) dR_(e,f)  = (grad_c grad_f phi) s_b s_e

and the weight, the distances inside it and every density built from the AOs
are carried as jets: (value, gradient, Hessian) over the 3 natm nuclear
coordinates, combined by the product and chain rules. Nothing is
differenced; the functional's own derivatives come from libxc (to third order
where a kernel is differentiated twice).

The functionals here, with the AO densities held fixed:

    energy(D)                  sum w e_xc[D]                    E_xc
    potential(g, D)            sum w v_i[D] rho_i[g]            Tr[g v_xc[D]]
    kernel_gradient(g, h, D)   sum w f_ij[D] rho_i[g] rho_j[h]  Tr[g f_xc[D] h]

the first two to second order, the kernel to first, and the
AO matrices of the first derivative of v_xc and f_xc contractions
(`potential_matrix_derivative`, `kernel_matrix_derivative`), which the orbital
response and its tangent read. Restricted densities, LDA and GGA.

Four-index-free but held whole per tile of points: (n, nao, D, D) arrays
per tile, D = 3 natm, the tile sized to stay inside DENSE_HESSIAN_MAX_GB
(`point_tile`). Small molecules.
"""
import numpy as np
from pyscf.dft import numint

from src.Base.numerics.constants import BYTES_PER_GB, DENSE_HESSIAN_MAX_GB
from src.gradients.skeleton_tiles import becke_adjustment

XC_JET_POINT_TILE = 2000

# pyscf's eval_ao component order up to third derivatives
_ORDER = [()] + [(i,) for i in range(3)]
_ORDER += [(i, j) for i in range(3) for j in range(i, 3)]
_ORDER += [(i, j, k) for i in range(3) for j in range(i, 3)
           for k in range(j, 3)]
_COMP = {idx: n for n, idx in enumerate(_ORDER)}


def comp(*idx):
    """Position of the derivative grad_idx phi in pyscf's eval_ao output."""
    return _COMP[tuple(sorted(idx))]


class Jet:
    """Value, gradient and Hessian over D directions, per point: (n,),
    (n, D), (n, D, D)."""

    __slots__ = ('v', 'g', 'h')

    def __init__(self, v, g, h):
        self.v, self.g, self.h = v, g, h

    @classmethod
    def constant(cls, v, ndir):
        v = np.asarray(v, float)
        n = v.shape[0]
        return cls(v, np.zeros((n, ndir)), np.zeros((n, ndir, ndir)))

    def __add__(self, o):
        if isinstance(o, Jet):
            return Jet(self.v + o.v, self.g + o.g, self.h + o.h)
        return Jet(self.v + o, self.g, self.h)

    __radd__ = __add__

    def __neg__(self):
        return Jet(-self.v, -self.g, -self.h)

    def __sub__(self, o):
        return self + (-o)

    def __rsub__(self, o):
        return (-self) + o

    def __mul__(self, o):
        if not isinstance(o, Jet):
            return Jet(self.v * o, self.g * np.asarray(o)[..., None]
                       if np.ndim(o) else self.g * o,
                       self.h * np.asarray(o)[..., None, None]
                       if np.ndim(o) else self.h * o)
        v = self.v * o.v
        g = self.g * o.v[:, None] + o.g * self.v[:, None]
        h = (self.h * o.v[:, None, None] + o.h * self.v[:, None, None]
             + self.g[:, :, None] * o.g[:, None, :]
             + o.g[:, :, None] * self.g[:, None, :])
        return Jet(v, g, h)

    __rmul__ = __mul__

    def apply(self, f0, f1, f2):
        """f(self) from f, f', f'' at the value."""
        return Jet(f0, f1[:, None] * self.g,
                   f1[:, None, None] * self.h
                   + f2[:, None, None] * self.g[:, :, None] * self.g[:, None, :])

    def reciprocal(self):
        r = 1.0 / self.v
        return self.apply(r, -r * r, 2.0 * r * r * r)

    def __truediv__(self, o):
        if isinstance(o, Jet):
            return self * o.reciprocal()
        return self * (1.0 / o)

    def sqrt(self):
        s = np.sqrt(self.v)
        return self.apply(s, 0.5 / s, -0.25 / (s * self.v))


def _coordinate_jet(values, index, ndir):
    """Jets of n points' coordinate that moves one to one with direction
    `index` (an array of direction numbers, one per point)."""
    n = len(values)
    g = np.zeros((n, ndir))
    g[np.arange(n), index] = 1.0
    return Jet(np.asarray(values, float), g, np.zeros((n, ndir, ndir)))


def becke_ratio_jets(mol, coords, owner, adjust):
    """Jet of P_o(r_k) / sum_b P_b(r_k) per point, the point riding with its
    owner (the same cell function as pyscf's C kernel and
    `skeleton_tiles.becke_weight_response`)."""
    natm, n = mol.natm, len(coords)
    ndir = 3 * natm
    R = mol.atom_coords()
    # point k minus atom a, as a jet: moves with R_o(k) and against R_a
    diff = {}
    for a in range(natm):
        comps = []
        for c in range(3):
            v = coords[:, c] - R[a, c]
            g = np.zeros((n, ndir))
            g[np.arange(n), 3 * owner + c] += 1.0
            g[:, 3 * a + c] -= 1.0
            comps.append(Jet(v, g, np.zeros((n, ndir, ndir))))
        diff[a] = comps
    dist = {a: (diff[a][0] * diff[a][0] + diff[a][1] * diff[a][1]
                + diff[a][2] * diff[a][2]).sqrt() for a in range(natm)}
    # the inter-atomic distances do not depend on the point: one row each,
    # broadcast against the points
    rab = {}
    for i in range(natm):
        for j in range(i):
            comps = []
            for c in range(3):
                g = np.zeros((1, ndir))
                g[0, 3 * i + c] = 1.0
                g[0, 3 * j + c] = -1.0
                comps.append(Jet(np.array([R[i, c] - R[j, c]]), g,
                                 np.zeros((1, ndir, ndir))))
            rab[i, j] = (comps[0] * comps[0] + comps[1] * comps[1]
                         + comps[2] * comps[2]).sqrt()
    P = [Jet.constant(np.ones(n), ndir) for _ in range(natm)]
    for i in range(natm):
        for j in range(i):
            mu = (dist[i] - dist[j]) / rab[i, j]
            nu = mu + (1.0 - mu * mu) * adjust[i, j]
            p = nu
            for _ in range(3):
                p = (3.0 - p * p) * p * 0.5
            P[i] = P[i] * ((1.0 - p) * 0.5)
            P[j] = P[j] * ((1.0 + p) * 0.5)
    Z = P[0]
    for a in range(1, natm):
        Z = Z + P[a]
    own = Jet(np.choose(owner, [p.v for p in P]),
              np.choose(owner[:, None], [p.g for p in P]),
              np.choose(owner[:, None, None], [p.h for p in P]))
    return own / Z


class GridTile:
    """One tile of the grid: weights' jets and the AOs with their nuclear
    derivative factors s_b = d_(b,o) - d_(b,a) per point and AO."""

    def __init__(self, mol, coords, weights, owner, adjust, deriv,
                 moving=True, volume=None):
        """moving=False holds the points and weights where they are (pyscf's
        Hessian's grid): only the AOs move, s_b = -d_(b,a). volume: the
        atomic quadrature weights (pyscf's `quadrature_weights`); None
        recovers them as weights / P_o/Z."""
        self.mol = mol
        self.natm = natm = mol.natm
        self.ndir = 3 * natm
        n = len(weights)
        if moving:
            ratio = becke_ratio_jets(mol, coords, owner, adjust)
            vol = weights / ratio.v if volume is None else volume
            self.w = ratio * vol
        else:
            self.w = Jet.constant(weights, self.ndir)
        self.ao = numint.eval_ao(mol, coords, deriv=deriv)
        ao_atom = np.zeros(mol.nao, dtype=int)
        for a, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
            ao_atom[p0:p1] = a
        s = np.zeros((n, mol.nao, natm))
        if moving:
            s[np.arange(n), :, owner] += 1.0
        s[:, np.arange(mol.nao), ao_atom] -= 1.0
        self.s = s                                   # (n, nao, natm)

    def ao_jet_parts(self, idx, order=2):
        """(value, d1, d2) of grad_idx phi_mu at every point:
        (n, nao), (n, nao, D), (n, nao, D, D); d2 None for order 1."""
        ao, s = self.ao, self.s
        n, nao, natm = s.shape
        val = ao[comp(*idx)]
        d1 = np.zeros((n, nao, natm, 3))
        for c in range(3):
            d1[..., c] = ao[comp(*idx, c)][..., None] * s
        D = self.ndir
        if order < 2:
            return val, d1.reshape(n, nao, D), None
        d2 = np.zeros((n, nao, natm, 3, natm, 3))
        for c in range(3):
            for f in range(3):
                d2[:, :, :, c, :, f] = (ao[comp(*idx, c, f)][..., None, None]
                                        * s[..., :, None] * s[..., None, :])
        return val, d1.reshape(n, nao, D), d2.reshape(n, nao, D, D)

    def bilinear(self, X, a_idx, b_idx, order=2):
        """Jet of sum_mn X_mn (grad_a phi_m)(grad_b phi_n), X symmetric."""
        av, a1, a2 = self.ao_jet_parts(a_idx, order)
        bv, b1, b2 = ((av, a1, a2) if a_idx == b_idx
                      else self.ao_jet_parts(b_idx, order))
        Xb = bv @ X                                  # (n, nao)
        v = np.einsum('km,km->k', av, Xb)
        g = (np.einsum('kmd,km->kd', a1, Xb)
             + np.einsum('km,kmd->kd', av @ X, b1))
        if order < 2:
            return Jet(v, g, None)
        Xb1 = np.einsum('mn,knd->kmd', X, b1)
        h = (np.einsum('kmde,km->kde', a2, Xb)
             + np.einsum('km,kmde->kde', av @ X, b2)
             + np.einsum('kmd,kme->kde', a1, Xb1)
             + np.einsum('kme,kmd->kde', a1, Xb1))
        return Jet(v, g, h)

    def density(self, X, xctype, order=2):
        """[rho, (grad rho)_x,y,z] as jets of a symmetric AO matrix X."""
        out = [self.bilinear(X, (), (), order)]
        if xctype == 'GGA':
            for i in range(3):
                j = self.bilinear(X, (i,), (), order)
                out.append(Jet(2.0 * j.v, 2.0 * j.g,
                               None if j.h is None else 2.0 * j.h))
        return out


def point_tile(mol, budget_gb=DENSE_HESSIAN_MAX_GB):
    """Points per tile: XC_JET_POINT_TILE, fewer where a tile's
    (n, nao, D, D) arrays (a handful alive at once) would pass the budget."""
    per_point = 8 * 8 * mol.nao * (3 * mol.natm) ** 2
    return int(max(1, min(XC_JET_POINT_TILE,
                          budget_gb * BYTES_PER_GB // per_point)))


def _tiles(mol, grids):
    """(coords, weights, owner, volume) of the grid's real points, in tiles;
    padding and zero-weight points carry nothing, derivatives included."""
    if grids.coords is None:
        grids.build()
    owner = getattr(grids, 'atm_idx', None)
    if owner is None:
        raise RuntimeError("the grid does not record each point's atom "
                           "(pyscf's Grids.atm_idx), which the points' motion "
                           "needs")
    coords, weights = grids.coords, grids.weights
    vol = getattr(grids, 'quadrature_weights', None)
    keep = (owner >= 0) & (weights != 0.0)
    coords, weights, owner = coords[keep], weights[keep], owner[keep]
    vol = None if vol is None else np.asarray(vol)[keep]
    step = point_tile(mol)
    for p0 in range(0, len(weights), step):
        p1 = min(p0 + step, len(weights))
        yield (coords[p0:p1], weights[p0:p1], owner[p0:p1],
               None if vol is None else vol[p0:p1])


def _xc(ni, xc_code, rho, xctype, deriv):
    """libxc's derivatives in pyscf's 'eff' layout, shaped (nvar,)*k + (n,)."""
    r = rho[0].v if xctype == 'LDA' else np.array([j.v for j in rho])
    out = ni.eval_xc_eff(xc_code, r, deriv=deriv, xctype=xctype, spin=0)
    nvar, n = len(rho), len(rho[0].v)
    shaped = [np.asarray(out[0]) * rho[0].v]
    for k in range(1, deriv + 1):
        shaped.append(np.reshape(out[k], (nvar,) * k + (n,)))
    return shaped


def _second(jets_out):
    """(gradient (D,), Hessian (D, D)) of sum over points of one jet."""
    return jets_out.g.sum(axis=0), jets_out.h.sum(axis=0)


def _compose(rho, f0, f1, f2):
    """Jet of F(rho) from F, dF/drho_i, d2F/drho_i drho_j at the value."""
    rg = rho_stack_g(rho)
    g = np.einsum('ik,ikd->kd', f1, rg)
    h = (np.einsum('ik,ikde->kde', f1, rho_stack_h(rho))
         + np.einsum('ijk,ikd,jke->kde', f2, rg, rg, optimize=True))
    return Jet(f0, g, h)


def rho_stack_g(rho):
    return np.stack([j.g for j in rho])


def rho_stack_h(rho):
    return np.stack([j.h for j in rho])


def _check(ni, xc_code):
    xctype = ni._xc_type(xc_code)
    if xctype not in ('LDA', 'GGA'):
        raise NotImplementedError(f'xc grid jets for a {xctype} functional')
    return xctype


def energy(mol, grids, ni, xc_code, D, moving=True):
    """(gradient (natm, 3), Hessian (natm, natm, 3, 3)) of E_xc[D], D held,
    the grid moving with the atoms (moving=False: held, pyscf's Hessian's)."""
    xctype = _check(ni, xc_code)
    adjust = becke_adjustment(mol, grids)
    deriv = 2 if xctype == 'LDA' else 3
    ndir = 3 * mol.natm
    G, H = np.zeros(ndir), np.zeros((ndir, ndir))
    for coords, weights, owner, vol in _tiles(mol, grids):
        t = GridTile(mol, coords, weights, owner, adjust, deriv, moving, vol)
        rho = t.density(D, xctype)
        e, v, f = _xc(ni, xc_code, rho, xctype, 2)
        Phi = t.w * _compose(rho, e, v, f)
        g, h = _second(Phi)
        G += g
        H += h
    return _shaped(G, H, mol.natm)


def potential(mol, grids, ni, xc_code, g_ao, D):
    """(gradient, Hessian) of Tr[g v_xc[D]] = sum w v_i[D] rho_i[g], g and D
    held, the grid moving with the atoms."""
    xctype = _check(ni, xc_code)
    adjust = becke_adjustment(mol, grids)
    deriv = 2 if xctype == 'LDA' else 3
    ndir = 3 * mol.natm
    G, H = np.zeros(ndir), np.zeros((ndir, ndir))
    for coords, weights, owner, vol in _tiles(mol, grids):
        t = GridTile(mol, coords, weights, owner, adjust, deriv, volume=vol)
        rho = t.density(D, xctype)
        rg = t.density(g_ao, xctype)
        _, v, f, k = _xc(ni, xc_code, rho, xctype, 3)
        acc = None
        for i in range(len(rho)):
            vi = _compose(rho, v[i], f[i], k[i])
            term = vi * rg[i]
            acc = term if acc is None else acc + term
        g, h = _second(t.w * acc)
        G += g
        H += h
    return _shaped(G, H, mol.natm)


def _shaped(G, H, natm):
    return (G.reshape(natm, 3),
            H.reshape(natm, 3, natm, 3).transpose(0, 2, 1, 3))


# ---------------------------------------------------------------------------
# first derivatives of AO matrices, and of the kernel functional
# ---------------------------------------------------------------------------

def _first_compose(rho, f0, f1):
    """First-order jet of F(rho) from F and dF/drho_i."""
    return Jet(f0, np.einsum('ik,ikd->kd', f1, rho_stack_g(rho)), None)


def _jmul(a, b):
    """First-order product of jets."""
    return Jet(a.v * b.v, a.g * b.v[:, None] + b.g * a.v[:, None], None)


def _matrix_derivative(t, coef, xctype):
    """(D, nao, nao) of d/dR sum_k c_j(k) B^j_mn(k) for first-order jets
    c_j: B^0 = phi_m phi_n and, for a GGA, B^i = grad_i phi_m phi_n +
    phi_m grad_i phi_n (the derivative of rho_i with respect to the AO
    matrix)."""
    pv, p1, _ = t.ao_jet_parts((), 1)
    out = (np.einsum('kd,km,kn->dmn', coef[0].g, pv, pv, optimize=True)
           + 2.0 * np.einsum('k,kmd,kn->dmn', coef[0].v, p1, pv,
                             optimize=True))
    if xctype == 'GGA':
        for i in range(3):
            qv, q1, _ = t.ao_jet_parts((i,), 1)
            c = coef[i + 1]
            out += 2.0 * np.einsum('kd,km,kn->dmn', c.g, qv, pv,
                                   optimize=True)
            out += 2.0 * np.einsum('k,kmd,kn->dmn', c.v, q1, pv,
                                   optimize=True)
            out += 2.0 * np.einsum('k,km,knd->dmn', c.v, qv, p1,
                                   optimize=True)
    # each term above is the m-n half of a symmetric matrix
    out = 0.5 * (out + out.transpose(0, 2, 1))
    return out


def potential_matrix_derivative(mol, grids, ni, xc_code, D, moving=True):
    """(natm, 3, nao, nao): d v_xc[D]_mn / dR with D held, the grid moving
    with the atoms (moving=False: held). The exchange-correlation part of the
    skeleton Fock derivative."""
    xctype = _check(ni, xc_code)
    adjust = becke_adjustment(mol, grids)
    deriv = 1 if xctype == 'LDA' else 2
    nao = mol.nao
    out = np.zeros((3 * mol.natm, nao, nao))
    for coords, weights, owner, vol in _tiles(mol, grids):
        t = GridTile(mol, coords, weights, owner, adjust, deriv, moving, vol)
        rho = t.density(D, xctype, order=1)
        _, v, f = _xc(ni, xc_code, rho, xctype, 2)
        coef = [_jmul(Jet(t.w.v, t.w.g, None),
                      _first_compose(rho, v[j], f[j]))
                for j in range(len(rho))]
        out += _matrix_derivative(t, coef, xctype)
    return out.reshape(mol.natm, 3, nao, nao)


def kernel_matrix_derivative(mol, grids, ni, xc_code, g_ao, D):
    """(natm, 3, nao, nao): d (f_xc[D] g)_mn / dR with g and D held, the grid
    moving: the skeleton of the response kernel applied to g."""
    xctype = _check(ni, xc_code)
    adjust = becke_adjustment(mol, grids)
    deriv = 1 if xctype == 'LDA' else 2
    nao = mol.nao
    out = np.zeros((3 * mol.natm, nao, nao))
    for coords, weights, owner, vol in _tiles(mol, grids):
        t = GridTile(mol, coords, weights, owner, adjust, deriv, volume=vol)
        rho = t.density(D, xctype, order=1)
        rg = t.density(g_ao, xctype, order=1)
        _, _, f, k = _xc(ni, xc_code, rho, xctype, 3)
        w = Jet(t.w.v, t.w.g, None)
        coef = []
        for j in range(len(rho)):
            acc = None
            for i in range(len(rho)):
                term = _jmul(_first_compose(rho, f[i, j], k[i, j]), rg[i])
                acc = term if acc is None else Jet(acc.v + term.v,
                                                   acc.g + term.g, None)
            coef.append(_jmul(w, acc))
        out += _matrix_derivative(t, coef, xctype)
    return out.reshape(mol.natm, 3, nao, nao)


def kernel_gradient(mol, grids, ni, xc_code, g_ao, h_ao, D):
    """(natm, 3): d/dR sum w f_ij[D] rho_i[g] rho_j[h] = d Tr[g f_xc[D] h]/dR,
    g, h and D held, the grid moving."""
    xctype = _check(ni, xc_code)
    adjust = becke_adjustment(mol, grids)
    deriv = 1 if xctype == 'LDA' else 2
    G = np.zeros(3 * mol.natm)
    for coords, weights, owner, vol in _tiles(mol, grids):
        t = GridTile(mol, coords, weights, owner, adjust, deriv, volume=vol)
        rho = t.density(D, xctype, order=1)
        rg = t.density(g_ao, xctype, order=1)
        rh = t.density(h_ao, xctype, order=1)
        _, _, f, k = _xc(ni, xc_code, rho, xctype, 3)
        w = Jet(t.w.v, t.w.g, None)
        for i in range(len(rho)):
            for j in range(len(rho)):
                term = _jmul(_jmul(_first_compose(rho, f[i, j], k[i, j]),
                                   rg[i]), rh[j])
                G += _jmul(w, term).g.sum(axis=0)
    return G.reshape(mol.natm, 3)


def kernel_density_matrix(mol, grids, ni, xc_code, g_ao, h_ao, D):
    """(nao, nao): sum w k_ijl[D] rho_i[g] rho_j[h] B^l_mn at this geometry,
    the response kernel f_xc g's change when D moves along h."""
    xctype = _check(ni, xc_code)
    adjust = becke_adjustment(mol, grids)
    deriv = 1 if xctype == 'LDA' else 2
    nao = mol.nao
    out = np.zeros((nao, nao))
    for coords, weights, owner, vol in _tiles(mol, grids):
        t = GridTile(mol, coords, weights, owner, adjust, deriv,
                     moving=False)
        rho = t.density(D, xctype, order=1)
        rg = t.density(g_ao, xctype, order=1)
        rh = t.density(h_ao, xctype, order=1)
        _, _, _, k = _xc(ni, xc_code, rho, xctype, 3)
        c = [weights * sum(k[i, j, l] * rg[i].v * rh[j].v
                           for i in range(len(rho)) for j in range(len(rho)))
             for l in range(len(rho))]
        pv = t.ao[0]
        m = np.einsum('k,km,kn->mn', c[0], pv, pv, optimize=True)
        if xctype == 'GGA':
            for i in range(3):
                q = t.ao[comp(i)]
                m += 2.0 * np.einsum('k,km,kn->mn', c[i + 1], q, pv,
                                     optimize=True)
        out += 0.5 * (m + m.T)
    return out
