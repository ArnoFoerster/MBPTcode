"""Arrays antisymmetric within groups of axes, stored as their unique elements.

`BlockPacker` maps one spin block of an excitation vector, antisymmetric within each index group, to its unique
elements (sorted index tuples within each group) and back; `perm_sign` is the sign of a permutation. The
density-fitted chain (dfbase), CCSDT and IP-UCC share them.
"""
from itertools import combinations, permutations, product

import numpy as np


def perm_sign(p):
    """Sign of the permutation p (a sequence of 0 .. n-1), from its inversions."""
    s = 1
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            if p[i] > p[j]:
                s = -s
    return s


class BlockPacker:
    """One antisymmetric block <-> its unique elements (sorted index tuples within each
    antisymmetric group)."""

    def __init__(self, types, groups, no, nv):
        self.shape = tuple(no if c == 'o' else nv for c in types)
        grouped = {a for g in groups for a in g}
        self.groups = list(groups) + [(a,) for a in range(len(types)) if a not in grouped]
        self.combos = [np.array(list(combinations(range(self.shape[g[0]]), len(g))), dtype=int)
                       .reshape(-1, len(g)) for g in self.groups]
        self.size = int(np.prod([len(c) for c in self.combos]))
        self.perms = [[(p, perm_sign(p)) for p in permutations(range(len(g)))] for g in self.groups]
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

    def _identity(self):
        return self._index([(tuple(range(len(g))), 1) for g in self.groups])

    def unpack(self, x):
        full = np.zeros(self.shape)
        grid = x.reshape([len(c) for c in self.combos])
        for choice in product(*self.perms):
            sign = np.prod([s for _, s in choice])
            full[self._index(choice)] = sign * grid
        return full

    def pack(self, full):
        return full[self._identity()].ravel()

    def diagonal(self, eps_o, eps_v):
        idx = self._identity()
        d = 0.0
        for ax, c in enumerate(self.types):
            d = d + (eps_v[idx[ax]] if c == 'v' else -eps_o[idx[ax]])
        return np.broadcast_to(d, [len(c) for c in self.combos]).ravel()
