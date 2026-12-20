"""Packed closed-shell excitation vectors: one element per Ms = 0 determinant (pair).

BlockPacker maps one spin block with antisymmetric index groups to its unique elements (sorted index tuples within
each group); PairParityPacker maps the opposite-spin doubles x(a,b,i,j), which obey x(a,b,i,j) = s x(b,a,j,i) under
the alpha <-> beta flip (s = +1 singlet, -1 triplet), to their unique pairs. SPIN_PARITY gives s of each spin.
"""
from itertools import combinations, permutations, product

import numpy as np

SPIN_PARITY = {'singlet': 1.0, 'triplet': -1.0}


def _perm_sign(p):
    """Sign of the permutation p (a tuple of 0 .. n-1), from its inversions."""
    s = 1
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            if p[i] > p[j]:
                s = -s
    return s


class BlockPacker:
    """One antisymmetric block <-> its unique elements (sorted index tuples within each antisymmetric group)."""

    def __init__(self, types, groups, no, nv):
        self.shape = tuple(no if c == 'o' else nv for c in types)
        grouped = {a for g in groups for a in g}
        self.groups = list(groups) + [(a,) for a in range(len(types)) if a not in grouped]
        self.combos = [np.array(list(combinations(range(self.shape[g[0]]), len(g))), dtype=int).reshape(-1, len(g))
                       for g in self.groups]
        self.size = int(np.prod([len(c) for c in self.combos]))
        self.perms = [[(p, _perm_sign(p)) for p in permutations(range(len(g)))] for g in self.groups]
        self.types = types

    def _index(self, choice):
        """Full-array index tuple for one permutation per group, broadcast over the unique-element grid."""
        idx = [None] * len(self.shape)
        ng = len(self.groups)
        for gi, (g, c, (p, _)) in enumerate(zip(self.groups, self.combos, choice)):
            shape = [1] * ng
            shape[gi] = len(c)
            for t, ax in enumerate(g):
                idx[ax] = c[:, p[t]].reshape(shape)
        return tuple(idx)

    def unpack(self, x):
        full = np.zeros(self.shape)
        grid = x.reshape([len(c) for c in self.combos])
        for choice in product(*self.perms):
            sign = np.prod([s for _, s in choice])
            full[self._index(choice)] = sign * grid
        return full

    def pack(self, full):
        ident = [(tuple(range(len(g))), 1) for g in self.groups]
        return full[self._index(ident)].ravel()

    def diagonal(self, eps_o, eps_v):
        ident = [(tuple(range(len(g))), 1) for g in self.groups]
        idx = self._index(ident)
        d = 0.0
        for ax, c in enumerate(self.types):
            d = d + (eps_v[idx[ax]] if c == 'v' else -eps_o[idx[ax]])
        return np.broadcast_to(d, [len(c) for c in self.combos]).ravel()


class PairParityPacker:
    """Opposite-spin doubles x(a,b,i,j) with x(a,b,i,j) = s x(b,a,j,i): unique pairs (ai) <= (bj), or < for s = -1."""

    def __init__(self, no, nv, s):
        self.no, self.nv, self.s = no, nv, s
        self.p, self.q = np.triu_indices(nv * no, k=0 if s > 0 else 1)
        self.size = len(self.p)

    def _flat(self):
        """Flat positions in a C-contiguous (nv, nv, no, no) array of the pair (a i, b j) of every unique element, and of
        its partner (b j, a i): the transposition to the pair matrix is a gather, never a transposed copy."""
        if not hasattr(self, '_src'):
            a, i = np.divmod(self.p, self.no)
            b, j = np.divmod(self.q, self.no)
            self._src = ((a * self.nv + b) * self.no + i) * self.no + j
            self._srcT = ((b * self.nv + a) * self.no + j) * self.no + i
        return self._src, self._srcT

    def _direct(self, full):
        """True for an array the flat gather reads as it is."""
        return full.flags.c_contiguous and full.shape == (self.nv, self.nv, self.no, self.no)

    def unpack(self, x):
        """x(a,b,i,j) as a C-contiguous (nv, nv, no, no) array, written at the unique pairs and their partners."""
        src, srcT = self._flat()
        out = np.zeros(self.nv * self.nv * self.no * self.no)
        out[src] = x
        out[srcT] = self.s * x
        return out.reshape(self.nv, self.nv, self.no, self.no)

    def pack(self, full):
        if self._direct(full):
            return full.ravel()[self._flat()[0]]
        n = self.nv * self.no
        return full.transpose(0, 2, 1, 3).reshape(n, n)[self.p, self.q]

    def pack_symmetrized(self, full):
        """pack(0.5 * (full + s * full(b,a,j,i))), the symmetrized array never made: the same element operations at
        the unique pairs, 0.5 * (x(a,b,i,j) + s x(b,a,j,i))."""
        if not self._direct(full):
            return self.pack(0.5 * (full + self.s * full.transpose(1, 0, 3, 2)))
        src, srcT = self._flat()
        flat = full.ravel()
        return 0.5 * (flat[src] + self.s * flat[srcT])

    def diagonal(self, eps_o, eps_v):
        d = (eps_v[:, None] - eps_o[None, :]).ravel()
        return d[self.p] + d[self.q]
