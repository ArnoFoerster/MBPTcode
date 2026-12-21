"""Packed closed-shell excitation vectors: one element per Ms = 0 determinant (pair).

BlockPacker maps one spin block with antisymmetric index groups to its unique elements (sorted index tuples within
each group); PairParityPacker maps the opposite-spin doubles x(a,b,i,j), which obey x(a,b,i,j) = s x(b,a,j,i) under
the alpha <-> beta flip (s = +1 singlet, -1 triplet), to their unique pairs. SPIN_PARITY gives s of each spin.
"""
import numpy as np

from src.SingleReference.CC.antisymmetric import BlockPacker  # noqa: F401  (re-exported for dfbase.space)

SPIN_PARITY = {'singlet': 1.0, 'triplet': -1.0}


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
