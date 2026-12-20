"""A four-index ERI partial held in the blocks it has, and its density-fitted
contractions.

The quasi-boson BSE's Omega depends on (pq|rs) only through the couplings
(pq|ia), the kernel's (ia|jb), (ij|ab) and (aj|bi), and the screening's
(ia|jb). Its partial Gamma_pqrs = dOmega/d(pq|rs) therefore lives in three
blocks,

    [p, q, i, a]  every orbital pair against an occupied-virtual pair,
    [i, j, a, b]  occupied-occupied against virtual-virtual,
    [a, j, b, i]  virtual-occupied against virtual-occupied,

about nocc * nvirt / norb^2 of the norb^4 array. `OVGamma4` stores just those
and takes the slice-assignments the partials are accumulated with, so the
code that builds Gamma is the same whichever holder it writes into, and
`to_dense` gives back the full array bit for bit.

Under RI, (pq|rs) = sum_P J_pq^P K_rs^P with K = J V^-1, and everything a
gradient needs from Gamma is the one three-index contraction

    G3_pq^P = sum_rs S_pqrs K_rs^P,
    S_pqrs  = Gamma_pqrs + Gamma_qprs + Gamma_rspq + Gamma_rsqp,

(`three_index`): the orbital-rotation gradient sum_rs (uq|rs) S_pqrs is
sum_qP J_uq^P G3_pq^P (`orbital_y_df`), and the RI derivative densities are
G3 / 4 and K^T G3 / 4 (`df_densities_thin`), what `df_assembly.df_densities`
makes from the fully symmetrised array. No nao^4 array is formed.
"""
import numpy as np


class OVGamma4:
    """The blocks [*, *, o, v], [o, o, v, v] and [v, o, v, o] of a (norb,)*4
    ERI partial (module docstring), indexed like the full array.

    A key is four entries, each the occupied slice, the virtual slice, the
    whole axis (`slice(None)` or 0:norb) or one orbital index; the key must
    lie inside one stored block, and any other is refused. `G[key]` is a
    view, so `G[key] += x` accumulates in place.
    """

    def __init__(self, norb, nocc):
        self.norb, self.nocc = int(norb), int(nocc)
        self.nvirt = self.norb - self.nocc
        no, nv = self.nocc, self.nvirt
        self.shape = (self.norb,) * 4
        self.pqov = np.zeros((self.norb, self.norb, no, nv))
        self.oovv = np.zeros((no, no, nv, nv))
        self.vovo = np.zeros((nv, no, nv, no))

    def _kind(self, k):
        """'o', 'v', 'all' or an orbital index for one entry of a key."""
        if isinstance(k, (int, np.integer)):
            return int(k)
        if isinstance(k, slice) and k.step in (None, 1):
            lo = 0 if k.start is None else k.start
            hi = self.norb if k.stop is None else k.stop
            if (lo, hi) == (0, self.nocc):
                return 'o'
            if (lo, hi) == (self.nocc, self.norb):
                return 'v'
            if (lo, hi) == (0, self.norb):
                return 'all'
        raise KeyError(f'OVGamma4 index {k!r}: the occupied or virtual slice, '
                       f'the whole axis or one orbital')

    def _span(self, kind):
        return {'o': slice(0, self.nocc), 'v': slice(self.nocc, self.norb),
                'all': slice(None)}.get(kind, kind)

    def __getitem__(self, key):
        if not (isinstance(key, tuple) and len(key) == 4):
            raise KeyError(f'OVGamma4 takes four indices, got {key!r}')
        k = tuple(self._kind(x) for x in key)
        if k[2:] == ('o', 'v'):
            return self.pqov[self._span(k[0]), self._span(k[1])]
        if k == ('o', 'o', 'v', 'v'):
            return self.oovv
        if k == ('v', 'o', 'v', 'o'):
            return self.vovo
        raise KeyError(f'OVGamma4 {k}: no stored block holds it (only '
                       f'[*, *, o, v], [o, o, v, v] and [v, o, v, o])')

    def __setitem__(self, key, value):
        view = self[key]
        if value is not view:
            view[...] = value

    def to_dense(self):
        """The full (norb,)*4 array, bitwise the one accumulated densely."""
        no = self.nocc
        o, v = slice(0, no), slice(no, self.norb)
        out = np.zeros(self.shape)
        out[:, :, o, v] = self.pqov
        out[o, o, v, v] = self.oovv
        out[v, o, v, o] = self.vovo
        return out

    @property
    def nbytes(self):
        return self.pqov.nbytes + self.oovv.nbytes + self.vovo.nbytes


def three_index(G, K):
    """G3_pq^P = sum_rs S_pqrs K_rs^P (module docstring) of an `OVGamma4`;
    K the fit coefficients (norb, norb, naux), symmetric in (r, s)."""
    no, n = G.nocc, G.norb
    o, v = slice(0, no), slice(no, n)
    out = np.zeros((n, n, K.shape[2]))
    # [p, q, i, a]: Gamma_pqrs and Gamma_qprs on (pq); Gamma_rspq, Gamma_rsqp
    # on the pair (ia) and its swap
    a = np.einsum('pqia,iaP->pqP', G.pqov, K[o, v], optimize=True)
    out += a
    out += a.transpose(1, 0, 2)
    b = np.einsum('pqia,pqP->iaP', G.pqov, K, optimize=True)
    out[o, v] += b
    out[v, o] += b.transpose(1, 0, 2)
    # [i, j, a, b]
    a = np.einsum('ijab,abP->ijP', G.oovv, K[v, v], optimize=True)
    out[o, o] += a + a.transpose(1, 0, 2)
    b = np.einsum('ijab,ijP->abP', G.oovv, K[o, o], optimize=True)
    out[v, v] += b + b.transpose(1, 0, 2)
    # [a, j, b, i]
    a = np.einsum('ajbi,biP->ajP', G.vovo, K[v, o], optimize=True)
    out[v, o] += a
    out[o, v] += a.transpose(1, 0, 2)
    b = np.einsum('ajbi,ajP->biP', G.vovo, K[v, o], optimize=True)
    out[v, o] += b
    out[o, v] += b.transpose(1, 0, 2)
    return out


def orbital_y_df(G3, J):
    """Y_up = sum_qP J_uq^P G3_pq^P: `grad_engine.orbital_Y` of a partial
    with no one-body part, on the integrals (uq|rs) = sum_P J_uq^P K_rs^P."""
    n = J.shape[0]
    return J.reshape(n, -1) @ G3.reshape(n, -1).T


def df_densities_thin(G3, C, K):
    """(Gamma3_ao, Gamma2) of `df_assembly.df_densities` from G3: the fully
    symmetrised partial contracted with K is G3 / 4."""
    g3 = 0.25 * G3
    naux = K.shape[2]
    gamma2 = K.reshape(-1, naux).T @ g3.reshape(-1, naux)
    gamma3_ao = np.einsum('mp,nq,pqP->mnP', C, C, g3, optimize=True)
    return gamma3_ao, 0.5 * (gamma2 + gamma2.T)
