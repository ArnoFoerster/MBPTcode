"""One shift for the dense quasi-boson orbitals without a quasiparticle that
are near-degenerate in the mean field.

An orbital of the dense quasi-boson set whose root has pole strength
QP_WINDOW_Z_MIN or less at the reference carries that root as a shift on its
mean-field energy, s_p = (root - eps_p)(R0), keyed by its index
(`dense_surfaces.frozen_shifts`). Two such orbitals of different character
can come within a few 1e-9 Ha of each other at a distorted geometry (two high
virtuals of a bent linear molecule). There the canonical orbitals swap
character over a distance set by their tiny coupling. With two different
shifts on the two indices, the excitation energy then turns with the pair's
rotation as (s_p - s_q) times the state's pair density, and the multiplier
solve meets a near-degenerate pair that carries a gradient. That is the
surface itself, not the solve: it is steep there.

The shifts are therefore blended over the Kohn-Sham near-degenerate frozen
orbitals on each side of the gap,

    s~_p = sum_q W_pq s_q / sum_q W_pq,    W_pp = 1,
    W_pq = b(|eps_p - eps_q|)  (p != q, the same side),

with b the Kohn-Sham pair rule's quintic switch (`qp_ks_block`, 1 below
Delta1, 0 above Delta2). Two frozen orbitals well inside Delta1 then carry
one shift, so the pair's diagonal is eps + s~ 1 and rotating the two into
each other leaves the energy unchanged. Far from every other frozen orbital,
W is the identity and the shifts are the reference's, bitwise. The blend
moves with the mean-field energies alone; its adjoint is the switch's slope,
onto eps (`eps_adjoint`).
"""
import numpy as np

from src.Base.numerical_flags import flag
from src.gradients.gwbse.qp_switch import switch


class FrozenShiftBlend:
    """The blended shifts of one geometry (module docstring).

    eps: the mean-field energies here; frozen: {p: s_p} the reference's
    shifts; nocc: the occupied count, which sets the two sides; rule: the
    Kohn-Sham pair rule's (Delta1, Delta2) in Ha.
    """

    def __init__(self, eps, frozen, nocc, rule):
        self.orbitals = sorted(int(p) for p in frozen)
        self.s = np.array([float(frozen[p]) for p in self.orbitals])
        eps = np.asarray(eps, float)
        n = len(self.orbitals)
        self.W = np.eye(n)
        self.dW = np.zeros((n, n))      # dW_pq / d(eps_q - eps_p)
        for i, p in enumerate(self.orbitals):
            for j in range(i + 1, n):
                q = self.orbitals[j]
                if (p < nocc) != (q < nocc):
                    continue
                gap = eps[q] - eps[p]
                b, db = switch(abs(gap), *rule)
                if b > 0.0:
                    self.W[i, j] = self.W[j, i] = b
                    self.dW[i, j] = db * np.sign(gap)
                    self.dW[j, i] = -self.dW[i, j]
        self.active = bool(n and np.any(self.W - np.eye(n)))
        self.D = self.W.sum(axis=1)
        self.blended = (self.W @ self.s) / self.D if self.active else self.s

    @property
    def shifts(self):
        """{p: s~_p}."""
        return dict(zip(self.orbitals, (float(x) for x in self.blended)))

    def record(self):
        """The blended pairs: [{'orbitals', 'weight', 'shifts_Ha'}]."""
        out = []
        n = len(self.orbitals)
        for i in range(n):
            for j in range(i + 1, n):
                if self.W[i, j] > 0.0:
                    out.append({'orbitals': [self.orbitals[i], self.orbitals[j]],
                                'weight': float(self.W[i, j]),
                                'shifts_Ha': [float(self.s[i]), float(self.s[j])]})
        return out

    def flag(self):
        """Flag 'qp_frozen_shift_blended' with the pairs, where any."""
        if self.active:
            pairs = [r['orbitals'] for r in self.record()]
            flag('qp_frozen_shift_blended',
                 f'dense quasi-boson BSE: the orbitals without a quasiparticle '
                 f'{pairs} are near-degenerate in the mean field here; each '
                 f'pair carries the weighted mean of its reference shifts',
                 RuntimeWarning, stacklevel=3)

    def eps_adjoint(self, c, norb):
        """(norb,) the weight sum_p c_p ds~_p/deps of `c` (norb,) on the
        frozen orbitals' BSE diagonals: ds~_p/dW_pq = (s_q - s~_p) / D_p and
        W_pq moves with eps_q - eps_p."""
        out = np.zeros(norb)
        if not self.active:
            return out
        cf = np.asarray(c, float)[self.orbitals]
        # g_pq = c_p (s_q - s~_p) / D_p dW_pq/d(eps_q - eps_p)
        g = (cf / self.D)[:, None] * (self.s[None, :] - self.blended[:, None]) * self.dW
        np.add.at(out, self.orbitals, g.sum(axis=0) - g.sum(axis=1))
        return out
