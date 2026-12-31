"""First and second nuclear derivatives of the AO-product interpolation fit
(`Base.factorization.ao_product_fit`), blocked: the tangent of the fit along a
direction, the force of fixed adjoints and that force's own tangent.

The fit on points r_g carried by the atoms' frames, which turn with the
body frame:

    X[g,m] = chi_m(r_g),  A = X X^T,  s_g = A_gg,  d = 1/s
    G = (A o A) o (d d^T) + reg 1,    E[P,g] = sum_mn (mn|P) X_gm X_gn
    F = V^-1 E,   Y = F diag(d) G^-1,   M = Y diag(d)

An energy hands the adjoints (Xb, Mb, Vb) on (X, M, V) at fixed orbitals. The
reverse pass takes them to (Xb', Eb, Vb') and the force is

    g_x = <Xb', X^x> + <Eb, E^x> + <Vb', V^x>,

X^x, E^x, V^x the derivatives along coordinate x, E^x with the points' and the
AOs' motion in it. Its derivative along y, with the changes of the adjoints
the energy hands in (`FitAdjoint.column`), is

    <dXb', X^x> + <Eb', E^x> + <dVb', V^x>                     (response)
    + <Xb', X^xy> + <Eb, E^xy> + <Vb', V^xy>                   (`second`)

with dXb', dEb, dVb' from the reverse pass differentiated line by line. The
second line needs no response and is formed once for every pair (x, y).

What makes this fit in memory is that E^x is a combination of images that know
no direction:

    S[c,a] = sum_{m in a} (grad_c chi_m) sum_n (mn|P) X_gn
    I[c,a] = sum_{m in a} X_gm sum_n (grad_c m n|P) X_gn
    E^(a,x) = 2 sum_c r^x_gc S[c] - 2 S[x,a] - 2 I[x,a] + 2 [P on a] I[x]

(S[c], I[c] summed over the atoms, r^x the points' motion). The motions are
subtracted before the images are summed: a point and an AO of one atom move
nearly together, and G^-1 would amplify what is left of two large sums. One
pass over blocks of auxiliary functions and tiles of points makes them, and
serves every direction of a batch: E^v is formed for as many directions as a
budget holds, and their dEb is contracted in one more pass when the batch is
complete (`FitAdjoint.rest`). The three-centre integrals are never held.

One direction then costs a few matrix products and triangular solves of
naux npts^2 operations; the second line costs each atom's share of the
three-centre images, naux npts nao^2 in all.

`FitDerivatives` is the fit and its tangents, `FitAdjoint` one energy's
adjoints on it: several energies share the first.
"""
from types import SimpleNamespace

import numpy as np
import scipy.linalg

from src.Base.factorization.ao_product_fit import balanced_gram
from src.Base.numerics.constants import (BYTES_PER_GB, FIT_TANGENTS_MAX_GB,
                                         THREE_CENTER_BLOCK_BYTES)
from src.Base.utils.parallel.threads import (blas_single_threaded,
                                             openmp_threads, row_map)
from src.gradients.df_second_derivative import (three_centre,
                                                three_centre_second,
                                                two_centre_second)
from src.gradients.body_frame_derivatives import (rotation_second,
                                                  rotation_tangent)

#: Points per tile of a three-centre image: small enough that a tile stays in
#: a core's cache.
POINT_TILE = 64


def _sym(a):
    return 0.5 * (a + a.T)


def ao_hessian(mol, coords):
    """(3, 3, nk, nao): d^2 chi_m / dr_a dr_b at the points."""
    v = mol.eval_gto('GTOval_sph_deriv2', coords)[4:]   # xx xy xz yy yz zz
    out = np.empty((3, 3) + v.shape[1:])
    for k, (a, b) in enumerate(((0, 0), (0, 1), (0, 2), (1, 1), (1, 2),
                                (2, 2))):
        out[a, b] = out[b, a] = v[k]
    return out


class FitPoints:
    """The interpolation points and their motion with the nuclei: local
    coordinates, frozen frames and the body frame's rotation."""

    def __init__(self, mol, coords, pts_local, frames, owner, body):
        self.mol, self.coords, self.body = mol, coords, body
        self.owner = np.asarray(owner)
        # p_g F0_i: the points before the body frame's rotation
        self.arms = np.vstack([p @ f for p, f in zip(
            pts_local, np.asarray(frames, float))])

    def motion(self, v):
        """(npts, 3): the points' displacement along v (natm, 3)."""
        dq = rotation_tangent(self.body, self.mol.atom_coords(), v)
        return v[self.owner] + self.arms @ dq

    def second(self, w):
        """(3 natm, 3 natm): sum_g w_g . d2 r_g over pairs of coordinates,
        w (npts, 3)."""
        n = 3 * self.mol.natm
        out = np.zeros((n, n))
        if self.body.fixed:
            return out
        pull = self.arms.T @ w
        unit = np.eye(n).reshape(n, -1, 3)
        R = self.mol.atom_coords()
        for i in range(n):
            for j in range(i, n):
                out[i, j] = out[j, i] = np.sum(pull * rotation_second(
                    self.body, R, unit[i], unit[j]))
        return out


class FitDerivatives:
    """The fit on `points` and its tangents along nuclear directions.

    numerics: the fit's (None: the defaults, as the factor chains take);
    M: the fit itself where the caller holds it, so these are the derivatives
    of its numbers (a second solve differs from them by the round-off that the
    Gram matrix's condition amplifies);
    budget_gb bounds the E^v a batch of directions holds. `expect` names the
    directions `along` will be asked for, in order, so that a batch is made in
    one pass."""

    def __init__(self, mol, auxmol, points, numerics=None,
                 budget_gb=FIT_TANGENTS_MAX_GB, M=None):
        self.mol, self.auxmol, self.points = mol, auxmol, points
        self.X = X = mol.eval_gto('GTOval_sph', points.coords)
        self.V = auxmol.intor('int2c2e', aosym='s1')
        G, self.d = balanced_gram(X, numerics)
        self.cho = scipy.linalg.cho_factor(G, lower=True, overwrite_a=True)
        self.cho_v = scipy.linalg.cho_factor(self.V, lower=True)
        self.A = X @ X.T
        self.grad = mol.eval_gto('GTOval_ip_sph', points.coords)
        self.ao = [slice(p0, p1) for p0, p1 in mol.aoslice_by_atom()[:, 2:]]
        aux = auxmol.aoslice_by_atom()[:, 2:]
        self.on = np.repeat(np.arange(mol.natm), aux[:, 1] - aux[:, 0])
        self.v1 = auxmol.intor('int2c2e_ip1', comp=3)
        self.F = scipy.linalg.cho_solve(self.cho_v, self._projection())
        if M is None:
            self.Y = self.on_gram(self.F * self.d)
            self.M = self.Y * self.d
        else:
            self.Y, self.M = M / self.d, M
        self.batch = max(1, int(budget_gb * BYTES_PER_GB // (8 * self.M.size)))
        unit = np.eye(3 * mol.natm).reshape(-1, mol.natm, 3)
        #: every coordinate's motion of the points, (3 natm, npts, 3)
        self.moves = np.array([points.motion(u) for u in unit])
        self.directions = np.empty((0, mol.natm, 3))
        self._at, self._E, self._forward = 0, None, None

    def on_gram(self, B):
        """B G^-1 of a (naux, npts) array."""
        return scipy.linalg.cho_solve(self.cho, B.T).T

    # ------------------------------------------------- three-centre images
    def _aux_blocks(self):
        """[(shell0, shell1, function0, function1)]: blocks whose integrals
        and images stay within THREE_CENTER_BLOCK_BYTES."""
        loc, nbas = self.auxmol.ao_loc_nr(), self.auxmol.nbas
        words = 8 * self.mol.nao ** 2 + 6 * self.mol.natm * len(self.X)
        width = max(1, THREE_CENTER_BLOCK_BYTES // (8 * words))
        out, s0 = [], 0
        for s1 in range(1, nbas + 1):
            if s1 == nbas or loc[s1 + 1] - loc[s0] > width:
                out.append((s0, s1, loc[s0], loc[s1]))
                s0 = s1
        return out

    def _integrals(self, k0, k1, first=True):
        """The operands of `_image` for a block of auxiliary shells: (mn|P)
        and, with first, (grad_c m n|P) for each c, as (nao P, nao)."""
        def fetch(name, comp):
            j = three_centre(self.mol, self.auxmol, name, comp, (k0, k1))
            return np.ascontiguousarray(j.transpose(0, 1, 3, 2))
        j = fetch('int3c2e', 1)[0]
        return (j, fetch('int3c2e_ip1', 3)) if first else j

    @staticmethod
    def _image(j, Z):
        """(m, P, g): sum_n j[m, P, n] Z_gn."""
        m, naux, n = j.shape
        return (j.reshape(-1, n) @ Z.T).reshape(m, naux, len(Z))

    def _over_points(self, fn):
        """fn(g0, g1) over tiles of the points, the tiles dealt over the
        threads; every write of fn is to its own points."""
        def tiles(r0, r1):
            for g0 in range(r0, r1, POINT_TILE):
                fn(g0, min(g0 + POINT_TILE, r1))
        with blas_single_threaded():
            row_map(tiles, len(self.X), openmp_threads())

    def _per_atom(self, t, Z, out):
        """out[a, P, g] = sum_{m in a} t[m, P, g] Z_gm."""
        for a, s in enumerate(self.ao):
            np.einsum('mPg,gm->Pg', t[s], Z[:, s], out=out[a])

    def _projection(self):
        """E."""
        E = np.empty((self.auxmol.nao, len(self.X)))
        for k0, k1, c0, c1 in self._aux_blocks():
            j = self._integrals(k0, k1, first=False)

            def tile(g0, g1):
                X = self.X[g0:g1]
                E[c0:c1, g0:g1] = np.einsum('mPg,gm->Pg',
                                            self._image(j, X), X)
            self._over_points(tile)
        return E

    def _images(self):
        """(P slice, S, I), each (3, natm, P, npts), block by block (module
        docstring)."""
        shape = (3, self.mol.natm)
        for k0, k1, c0, c1 in self._aux_blocks():
            j, j1 = self._integrals(k0, k1)
            S = np.empty(shape + (c1 - c0, len(self.X)))
            I = np.empty_like(S)

            def tile(g0, g1):
                X = self.X[g0:g1]
                t = self._image(j, X)
                for c in range(3):
                    self._per_atom(t, self.grad[c, g0:g1], S[c, ..., g0:g1])
                for c in range(3):
                    self._per_atom(self._image(j1[c], X), X,
                                   I[c, ..., g0:g1])
            self._over_points(tile)
            yield slice(c0, c1), S, I

    def _projections_along(self, first):
        """E^v of the batch that starts at direction `first`."""
        self._E = None
        vs = self.directions[first:first + self.batch]
        out = np.empty((len(vs),) + self.M.shape)
        moves = [np.tensordot(v.ravel(), self.moves, axes=1) for v in vs]
        for p, S, I in self._images():
            on = self.on[p]

            def some(k0, k1):
                for k in range(k0, k1):
                    e = np.zeros(S.shape[2:])
                    for a, va in enumerate(vs[k]):
                        e += np.einsum('gc,cPg->Pg', moves[k] - va, S[:, a])
                        e += np.einsum('Px,xPg->Pg', vs[k][on] - va, I[:, a])
                    out[k, p] = 2.0 * e
            row_map(some, len(vs), openmp_threads())
        self._E = (first, out)

    def contract_projections(self, held):
        """[(natm, 3)]: <Eb, E^x> over every coordinate for each array Eb
        (naux, npts) of `held`."""
        natm = self.mol.natm
        on_points = np.zeros((len(held), 3, natm, len(self.X)))
        # [x, a, b]: the AOs on atom a, the auxiliary functions on atom b
        pairs = np.zeros((len(held), 3, natm, natm))
        for p, S, I in self._images():
            def some(k0, k1):
                for k in range(k0, k1):
                    e = held[k][p]
                    on_points[k] += np.einsum('caPg,Pg->cag', S, e)
                    np.add.at(pairs[k].transpose(2, 0, 1), self.on[p],
                              np.einsum('xaPg,Pg->Pxa', I, e))
            row_map(some, len(held), openmp_threads())
        out = np.array([self._carried(w) for w in on_points])
        # an AO and an auxiliary function on one atom move together
        pairs[:, :, range(natm), range(natm)] = 0.0
        out += (pairs.sum(axis=2) - pairs.sum(axis=3)).transpose(0, 2, 1)
        return 2.0 * out

    def _carried(self, w):
        """(natm, 3): sum_gac w[c, a, g] (r^x_gc - R^x_ac) over every
        coordinate x: the points' motion relative to the atoms."""
        natm, out = self.mol.natm, np.empty((self.mol.natm, 3))
        w = w.transpose(1, 2, 0)
        for b, x in np.ndindex(natm, 3):
            move = np.repeat(self.moves[3 * b + x][None], natm, axis=0)
            move[b, :, x] -= 1.0
            out[b, x] = np.sum(move * w)
        return out

    # ----------------------------------------------- collocation and metric
    def _collocation_along(self, v):
        """X^v."""
        dr = np.tensordot(v.ravel(), self.moves, axes=1)
        return np.hstack([np.einsum('cgm,gc->gm', self.grad[:, :, s], dr - va)
                          for s, va in zip(self.ao, v)])

    def on_points(self, W, arrays, g=slice(None)):
        """(len(arrays), natm, npts): sum_{m in atom} W_gm f_gm on the points
        g W stands on."""
        return np.array([[np.einsum('gm,gm->g', W[:, s], f[g][:, s])
                          for s in self.ao] for f in arrays])

    def contract_collocation(self, W):
        """(natm, 3): <W, X^x> over every coordinate."""
        return self._carried(self.on_points(W, self.grad))

    def contract_metric(self, Vb):
        """(natm, 3): <Vb, V^x>, Vb symmetric."""
        out = np.zeros((self.mol.natm, 3))
        np.add.at(out, self.on, -2.0 * np.einsum('xPQ,PQ->Px', self.v1, Vb))
        return out

    def metric_along(self, v, v1=None):
        """V^v; v1: the first derivatives of another two-centre operator."""
        u = np.einsum('Px,xPQ->PQ', v[self.on], self.v1 if v1 is None else v1)
        return -(u + u.T)

    # ------------------------------------------------- along one direction
    def expect(self, directions):
        """Name the directions (n, natm, 3) to come."""
        directions = np.asarray(directions, float).reshape(
            -1, self.mol.natm, 3)
        if not np.array_equal(directions, self.directions):
            self.directions, self._E = directions, None
        self._at = 0

    def _place(self, v):
        """The index of v among the expected directions, looked for from the
        last one on; a direction nobody named is a batch of its own."""
        n = len(self.directions)
        for k in range(n):
            j = (self._at + k) % n
            if np.array_equal(self.directions[j], v):
                self._at = j
                return j
        self.expect([v])
        return 0

    def along(self, v):
        """The tangents of the fit's pieces along v (natm, 3), held for the
        last direction: the attributes X, M, V, A, d, N, P, G, F, Y are the
        derivatives of X, M, V, A, d, d d^T, A o A, G, F, Y."""
        v = np.asarray(v, float)
        if (self._forward is not None
                and np.array_equal(self._forward.v, v)):
            return self._forward
        self._forward = None
        j = self._place(v)
        first = j - j % self.batch
        if self._E is None or self._E[0] != first:
            self._projections_along(first)
        X, A, d, F, Y = self.X, self.A, self.d, self.F, self.Y
        t = SimpleNamespace(v=v.copy())
        t.X, t.V = self._collocation_along(v), self.metric_along(v)
        t.A = t.X @ X.T
        t.A += t.A.T
        t.d = -2.0 * d * d * np.einsum('gm,gm->g', X, t.X)
        t.N = np.outer(t.d, d)
        t.N += t.N.T
        t.P = 2.0 * A * t.A
        t.G = t.P * np.outer(d, d) + A * A * t.N
        t.F = scipy.linalg.cho_solve(self.cho_v,
                                     self._E[1][j - first] - t.V @ F)
        t.Y = self.on_gram(t.F * d + F * t.d - Y @ t.G)
        t.M = t.Y * d + Y * t.d
        self._forward = t
        return t


class FitAdjoint:
    """The reverse pass of one energy's adjoints (Xb, Mb, Vb) on (X, M, V) of
    a `FitDerivatives`, its force, second derivatives and tangents."""

    def __init__(self, fit, Xb, Mb, Vb):
        self.fit = fit
        X, A, d, F, Y = fit.X, fit.A, fit.d, fit.F, fit.Y
        self.Mb = Mb
        self.Bb = fit.on_gram(Mb * d)
        self.Gb = _sym(-Y.T @ self.Bb)
        self.Eb = scipy.linalg.cho_solve(fit.cho_v, self.Bb * d)
        self.Vb = _sym(Vb - self.Eb @ F.T)
        self.GP = self.Gb * A * A
        self.db = (np.einsum('Pg,Pg->g', Mb, Y)
                   + np.einsum('Pg,Pg->g', self.Bb, F) + 2.0 * self.GP @ d)
        self.sb = -d * d * self.db
        self.Ab = 2.0 * A * self.Gb * np.outer(d, d)
        self.Xb = Xb + 2.0 * (self.Ab @ X + self.sb[:, None] * X)
        self._waiting, self._rest = [], []

    def force(self):
        """(natm, 3): the fit's force."""
        return (self.fit.contract_collocation(self.Xb)
                + self.fit.contract_metric(self.Vb)
                + self.fit.contract_projections([self.Eb])[0])

    def column(self, t, dXb, dMb, dVb):
        """(natm, 3): the change of the force along the direction of t
        (`FitDerivatives.along`), dXb, dMb and dVb those of the adjoints
        handed in; without `second`'s part and without <dEb, E^x>, which
        `rest` hands over."""
        fit = self.fit
        X, A, d, F, Y = fit.X, fit.A, fit.d, fit.F, fit.Y
        dBb = fit.on_gram(dMb * d + self.Mb * t.d - self.Bb @ t.G)
        dGb = _sym(-(t.Y.T @ self.Bb + Y.T @ dBb))
        dEb = scipy.linalg.cho_solve(
            fit.cho_v, dBb * d + self.Bb * t.d - t.V @ self.Eb)
        dVb = _sym(dVb - dEb @ F.T - self.Eb @ t.F.T)
        ddb = sum(np.einsum('Pg,Pg->g', a, b) for a, b in (
            (dMb, Y), (self.Mb, t.Y), (dBb, F), (self.Bb, t.F)))
        ddb += 2.0 * ((dGb * A * A + self.Gb * t.P) @ d + self.GP @ t.d)
        dsb = -2.0 * d * t.d * self.db - d * d * ddb
        dAb = 2.0 * ((t.A * self.Gb + A * dGb) * np.outer(d, d)
                     + A * self.Gb * t.N)
        dXb = dXb + 2.0 * (dAb @ X + self.Ab @ t.X + dsb[:, None] * X
                           + self.sb[:, None] * t.X)
        self._waiting.append(dEb)
        if len(self._waiting) == fit.batch:
            self._flush()
        return fit.contract_collocation(dXb) + fit.contract_metric(dVb)

    def _flush(self):
        if self._waiting:
            self._rest += list(self.fit.contract_projections(self._waiting))
        self._waiting = []

    def rest(self):
        """[(natm, 3)]: <dEb, E^x> of every `column` since the last call, in
        their order."""
        self._flush()
        out, self._rest = self._rest, []
        return out

    # ------------------------------------------ second derivatives, once
    def second(self):
        """(natm, natm, 3, 3): <Xb', X^xy> + <Eb, E^xy> + <Vb', V^xy>."""
        fit = self.fit
        natm, X = fit.mol.natm, fit.X

        def density(c0, c1):
            """sum_g Eb_Pg X_gm X_gn of the auxiliary functions c0..c1."""
            return np.stack([X.T @ (e[:, None] * X)
                             for e in self.Eb[c0:c1]], axis=2)
        pairs, on_X = self._moving_products()
        out = pairs + self._collocation_second(self.Xb + on_X)
        out = out.reshape(natm, 3, natm, 3).transpose(0, 2, 1, 3)
        return (out + three_centre_second(fit.mol, fit.auxmol, density)
                + two_centre_second(fit.auxmol, self.Vb))

    def _moving_products(self):
        """((3 natm, 3 natm): the part of <Eb, E^xy> with X^x and X^y, or one
        of them and a derivative of the integral; (npts, nao):
        2 sum_P Eb (mn|P) X_gn, what meets X^xy).

        With E = sum (mn|P) X X these are 2 (mn|P) X^x X^y and
        2 (mn|P)^x X^y X + 2 (mn|P)^y X^x X. For each coordinate x the
        contraction with everything but X^y is an (nao, points) array
        (`moved`, `deriv`), closed with grad_d chi summed over the AOs (what
        the points' motion meets) and over each atom's points (what the
        centres' meets)."""
        fit = self.fit
        mol, natm, npts = fit.mol, fit.mol.natm, len(fit.X)
        n = 3 * natm
        on_X = np.zeros((npts, mol.nao))
        g_moved, g_deriv = np.zeros((n, 3, npts)), np.zeros((n, 3, npts))
        # per tile, so that a sum does not depend on the threads' order
        b_moved, b_deriv = {}, {}

        for k0, k1, c0, c1 in fit._aux_blocks():
            j, j1 = fit._integrals(k0, k1)
            on = fit.on[c0:c1]
            held = {a: np.flatnonzero(on == a) for a in np.unique(on)}
            # n first, for the images over the moving AO n
            swapped = np.ascontiguousarray(j1.transpose(0, 3, 2, 1))

            def tile(g0, g1):
                g = slice(g0, g1)
                X, e = fit.X[g], self.Eb[c0:c1, g]
                on_b = np.zeros((2, n, natm, 3))

                def weighted(t, e):
                    """sum_P t[m, P, g] e_Pg as (g, m)."""
                    return np.einsum('mPg,Pg->gm', t, e)

                def close(i, z, on_g, b):
                    w = fit.on_points(z, fit.grad, g)
                    on_g[i, :, g0:g1] += w.sum(axis=1)
                    b[i] += w.sum(axis=2).T

                on_X[g] += weighted(fit._image(j, X), e)
                for c in range(3):
                    left = fit._image(j1[c], X)
                    whole = left + fit._image(swapped[c], X)
                    left = weighted(left, e)
                    for a, s in enumerate(fit.ao):
                        close(3 * a + c, weighted(fit._image(
                            j[:, :, s], fit.grad[c, g][:, s]), e),
                            g_moved, on_b[0])
                        z = -weighted(fit._image(swapped[c][:, :, s],
                                                 X[:, s]), e)
                        z[:, s] -= left[:, s]
                        if a in held:
                            z += weighted(whole[:, held[a]], e[held[a]])
                        close(3 * a + c, z, g_deriv, on_b[1])
                b_moved[c0, g0], b_deriv[c0, g0] = on_b
            fit._over_points(tile)
        b_moved, b_deriv = (sum(b[k] for k in sorted(b)).reshape(n, n)
                            for b in (b_moved, b_deriv))
        r = fit.moves
        both = g_moved.reshape(natm, 3, 3, npts).sum(axis=0)
        one = np.einsum('igc,jcg->ij', r, g_moved, optimize=True)
        out = (np.einsum('igc,cdg,jgd->ij', r, both, r, optimize=True)
               - one - one.T + b_moved)
        cross = np.einsum('jgc,icg->ij', r, g_deriv, optimize=True) - b_deriv
        return 2.0 * (out + cross + cross.T), 2.0 * on_X

    def _collocation_second(self, W):
        """(3 natm, 3 natm): <W, X^xy>, the AO Hessian on the two point minus
        centre displacements and the gradient on the points' own second
        derivative."""
        fit = self.fit
        natm, r = fit.mol.natm, fit.moves
        H = ao_hessian(fit.mol, fit.points.coords)
        h = fit.on_points(W, H.reshape((9,) + W.shape)).reshape(
            3, 3, natm, -1)
        out = np.einsum('igc,cdg,jgd->ij', r, h.sum(axis=2), r, optimize=True)
        one = np.einsum('jgd,xdag->axj', r, h, optimize=True).reshape(
            3 * natm, -1)
        out -= one + one.T
        own = h.sum(axis=3)
        for a in range(natm):
            out[3 * a:3 * a + 3, 3 * a:3 * a + 3] += own[:, :, a]
        w = np.einsum('gm,cgm->gc', W, fit.grad, optimize=True)
        return out + fit.points.second(w)
