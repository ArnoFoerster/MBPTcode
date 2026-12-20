"""A small reverse-mode tape over the numpy operations of an explicit coupled-cluster Lagrangian: contractions
(opt_einsum), sums, scaling, transposes, slices, gathers and block assembly. A reference tool, not a production path:
it serves the dense CC3 oracle (cc3.lagrangian_oracle), whose forward pass is too long to reverse by hand term by term,
and holds every intermediate of a pass in memory.

Every operation takes tape values (`Var`) or plain arrays (constants); an operation on constants only returns a plain
array and records nothing. `Tape.gradients(out, leaves)` runs the reverse pass of a scalar `out` and returns
d out / d leaf for every leaf (zeros where the leaf does not enter). Real and complex values alike, never conjugated:
a complex step x + i h dx through the forward and reverse passes gives the directional derivatives of both, exact to
O(h^2), which is how the oracles take second derivatives.

A contraction's operand may not repeat an index, and each of its indices must appear in the output or in another
operand (so that its adjoint is again one contraction); traces are taken against a constant identity.
"""
import itertools

import numpy as np
from opt_einsum import contract as _contract

_ids = itertools.count()


class Var:
    """A value on a tape."""
    __slots__ = ('val', 'tape', 'id')

    def __init__(self, val, tape):
        self.val, self.tape, self.id = val, tape, next(_ids)

    @property
    def shape(self):
        return self.val.shape

    def __getitem__(self, idx):
        return getitem(self, idx)

    def __add__(self, other):
        return add(self, other)

    __radd__ = __add__

    def __sub__(self, other):
        return add(self, scale(other, -1.0))

    def __rsub__(self, other):
        return add(other, scale(self, -1.0))

    def __neg__(self):
        return scale(self, -1.0)

    def __mul__(self, c):
        return mul(self, c)

    __rmul__ = __mul__

    def transpose(self, *axes):
        return transpose(self, axes[0] if len(axes) == 1 and isinstance(axes[0], (tuple, list)) else axes)


class Tape:
    """The ordered record of the operations on Vars."""

    def __init__(self):
        self.ops = []

    def leaf(self, value):
        return Var(np.asarray(value), self)

    def gradients(self, out, leaves, seed=1.0):
        """[d out / d leaf] (arrays, zeros where a leaf does not enter) of the Var `out` (scalar, or seeded with an
        array of its shape)."""
        grads = {out.id: np.asarray(seed)}
        for res, inputs in reversed(self.ops):
            g = grads.pop(res.id, None)
            if g is None:
                continue
            for var, vjp in inputs:
                c = vjp(g)
                prev = grads.get(var.id)
                grads[var.id] = c if prev is None else prev + c
        out_grads = []
        for leaf in leaves:
            g = grads.get(leaf.id)
            out_grads.append(np.zeros_like(leaf.val) if g is None else g)
        return out_grads


def val(x):
    return x.val if isinstance(x, Var) else x


def _tape(*xs):
    for x in xs:
        if isinstance(x, Var):
            return x.tape
    return None


def _record(tape, value, inputs):
    out = Var(value, tape)
    tape.ops.append((out, [(x, f) for x, f in inputs if isinstance(x, Var)]))
    return out


def _adjoint(spec, k, vals):
    """d/d(operand k) of contract(spec, *vals) as a function of the output's adjoint g."""
    ins, out = spec.split('->')
    specs = ins.split(',')
    sk = specs[k]
    others = [(s, vals[j]) for j, s in enumerate(specs) if j != k]
    if len(set(sk)) != len(sk) or any(c not in out and all(c not in s for s, _ in others) for c in sk):
        raise ValueError(f'contract {spec!r}: operand {k} has a repeated or dangling index')
    shape = np.shape(vals[k])

    def vjp(g):
        if not out:
            return g * (_contract(','.join(s for s, _ in others) + '->' + sk, *[v for _, v in others])
                        if others else np.ones(shape))
        return _contract(out + ''.join(',' + s for s, _ in others) + '->' + sk, g, *[v for _, v in others])
    return vjp


def contract(spec, *ops):
    """opt_einsum's contract on Vars or arrays (module docstring for the allowed specs)."""
    return contract_sum([(1.0, spec, ops)])


def contract_sum(terms):
    """sum_k c_k contract(spec_k, *ops_k) over terms [(c_k, spec_k, ops_k)] of one output shape, made into one array:
    the tape keeps the output once, not one array per term."""
    res = None
    for c, spec, ops in terms:
        x = _contract(spec, *[val(o) for o in ops])
        if c != 1.0:
            x = c * x
        res = x if res is None else (res.__iadd__(x) if np.result_type(res, x) == res.dtype else res + x)
    tape = _tape(*[o for _, _, ops in terms for o in ops])
    if tape is None:
        return res
    inputs = []
    for c, spec, ops in terms:
        vals = [val(o) for o in ops]
        for k, o in enumerate(ops):
            if isinstance(o, Var):
                f = _adjoint(spec, k, vals)
                inputs.append((o, f if c == 1.0 else (lambda g, f=f, c=c: f(c * g))))
    return _record(tape, res, inputs)


def add(*xs):
    """The sum of Vars and arrays of one shape."""
    res = sum(val(x) for x in xs)
    tape = _tape(*xs)
    if tape is None:
        return res
    return _record(tape, res, [(x, lambda g: g) for x in xs])


def lincomb(terms):
    """sum_k c_k x_k of [(c_k, x_k)] (c_k scalar constants, x_k Vars or arrays of one shape): one output array,
    no copy per term."""
    vals = [(c, val(x)) for c, x in terms]
    res = None
    for c, v in vals:
        if res is None:
            res = np.array(v, dtype=np.result_type(v, c), copy=True)
            if c != 1.0:
                res *= c
        elif c == 1.0:
            res += v
        elif c == -1.0:
            res -= v
        else:
            res += c * v
    tape = _tape(*[x for _, x in terms])
    if tape is None:
        return res
    return _record(tape, res, [(x, (lambda g: g) if c == 1.0 else (lambda g, c=c: c * g)) for c, x in terms])


def scale(x, c):
    """c x, c a scalar constant."""
    if not isinstance(x, Var):
        return c * x
    return _record(x.tape, c * x.val, [(x, lambda g: c * g)])


def mul(x, y):
    """The elementwise product (a scalar, an array or a Var of the same shape)."""
    vx, vy = val(x), val(y)
    tape = _tape(x, y)
    if tape is None:
        return vx * vy
    return _record(tape, vx * vy, [(x, lambda g: g * vy), (y, lambda g: g * vx)])


def transpose(x, axes):
    if not isinstance(x, Var):
        return np.transpose(x, axes)
    inv = tuple(np.argsort(axes))
    return _record(x.tape, np.transpose(x.val, axes), [(x, lambda g: np.transpose(g, inv))])


def getitem(x, idx):
    """A basic slice of x (slices and integers only)."""
    if not isinstance(x, Var):
        return x[idx]
    shape = x.val.shape

    def vjp(g):
        z = np.zeros(shape, np.result_type(g, x.val))
        z[idx] = g
        return z
    return _record(x.tape, x.val[idx], [(x, vjp)])


def gather(x, index):
    """x[np.ix_(*index)] (index arrays per axis, repeats allowed)."""
    ix = np.ix_(*index)
    if not isinstance(x, Var):
        return x[ix]
    shape = x.val.shape

    def vjp(g):
        z = np.zeros(shape, np.result_type(g, x.val))
        np.add.at(z, ix, g)
        return z
    return _record(x.tape, x.val[ix], [(x, vjp)])


def assemble(shape, pieces, dtype=None):
    """The array of `shape`, zero except the pieces [(index, value)] added at their basic-slice indices."""
    vals = [val(p) for _, p in pieces]
    dt = np.result_type(*vals) if vals else (dtype or float)
    res = np.zeros(shape, dt)
    for (idx, _), v in zip(pieces, vals):
        res[idx] += v
    tape = _tape(*[p for _, p in pieces])
    if tape is None:
        return res
    return _record(tape, res, [(p, lambda g, idx=idx: g[idx]) for idx, p in pieces])
