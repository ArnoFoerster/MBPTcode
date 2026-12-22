"""Forward tangents of array expressions: a value and its derivative along one
direction, carried together.

The analytic Hessian differentiates a target's reverse pass once more along
each nuclear direction. Written on `Dual`s, a reverse pass is written once: run
with zero tangents it returns the adjoints, run with a direction's tangents it
returns the adjoints and their change. Products and contractions are taken by
`einsum`, one tangent term per factor that moves; a factor given as a plain
array is constant and costs nothing.
"""
import numpy as np


class Dual:
    """v and its tangent t (None: constant)."""

    __slots__ = ('v', 't')
    __array_ufunc__ = None          # array * Dual comes to Dual.__rmul__

    def __init__(self, v, t=None):
        self.v, self.t = v, t

    @property
    def tangent(self):
        """t as an array, zeros where the value is constant."""
        return np.zeros_like(np.asarray(self.v, float)) if self.t is None \
            else self.t

    def __add__(self, o):
        o = lift(o)
        return Dual(self.v + o.v, _sum(self.t, o.t))

    __radd__ = __add__

    def __neg__(self):
        return Dual(-self.v, None if self.t is None else -self.t)

    def __sub__(self, o):
        return self + (-lift(o))

    def __rsub__(self, o):
        return lift(o) - self

    def __mul__(self, o):
        """Elementwise, with numpy's broadcasting."""
        o = lift(o)
        t = None
        if self.t is not None:
            t = self.t * o.v
        if o.t is not None:
            t = _sum(t, self.v * o.t)
        return Dual(self.v * o.v, t)

    __rmul__ = __mul__

    def __getitem__(self, idx):
        return Dual(self.v[idx], None if self.t is None else self.t[idx])

    def reshape(self, *shape):
        return Dual(self.v.reshape(*shape),
                    None if self.t is None else self.t.reshape(*shape))

    def transpose(self, *axes):
        return Dual(self.v.transpose(*axes),
                    None if self.t is None else self.t.transpose(*axes))

    def sum(self, axis=None):
        return Dual(self.v.sum(axis=axis),
                    None if self.t is None else self.t.sum(axis=axis))

    def apply(self, f0, f1):
        """f(self) elementwise from f and f' at self.v."""
        return Dual(f0, None if self.t is None else f1 * self.t)

    def reciprocal(self):
        r = 1.0 / self.v
        return self.apply(r, -r * r)


def lift(x):
    return x if isinstance(x, Dual) else Dual(x)


def _sum(a, b):
    if a is None:
        return b
    return a if b is None else a + b


def einsum(spec, *ops):
    """np.einsum on Duals or arrays, by the product rule."""
    ops = [lift(x) for x in ops]
    v = np.einsum(spec, *[x.v for x in ops], optimize=True)
    t = None
    for i, x in enumerate(ops):
        if x.t is not None:
            t = _sum(t, np.einsum(spec, *[x.t if j == i else y.v
                                          for j, y in enumerate(ops)],
                                  optimize=True))
    return Dual(v, t)


def matmul(a, b):
    a, b = lift(a), lift(b)
    t = None
    if a.t is not None:
        t = a.t @ b.v
    if b.t is not None:
        t = _sum(t, a.v @ b.t)
    return Dual(a.v @ b.v, t)


def symmetrized(m):
    """(m + m^T) / 2 of a square Dual."""
    return 0.5 * (m + m.transpose(1, 0))
