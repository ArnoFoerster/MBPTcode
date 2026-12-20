"""One entry point for the tensor contractions of the device coupled-cluster codes:

    out = contract('abde,dec->abc', W, t, out=r, alpha=0.5, beta=1.0)     # r = 0.5 W.t + 1.0 r
    res = contract('ijab,jb->ia', t2, f)                                    # a new array

on the operands' array module (numpy, CuPy, or the module passed as `xp`). Today the contraction is that module's
einsum (`optimize=True` for three or more operands), and `out` is updated by `scale_into`, one fused elementwise
pass `out = alpha * res + beta * out` on a device (two in-place steps on the host); the arithmetic is the one the
CCSDT and IP/EA-EOM-CCSDT device codes used before this module, so their results are unchanged bit for bit. Faster
realizations (cached layout plans, batched GEMMs, permuted output written directly) come behind the same signature,
each with its own exactness gate.

Every call reports to the profiling hook (`src/Base/utils/device_profile.py`) under 'einsum <spec>' (or `label`),
with its flops (`flops`); off, that costs one flag check.
"""
import numpy as np

from src.Base.utils import device_profile

_AXPBY = {}


def _module(xp, operands):
    if xp is not None:
        return xp
    for o in operands:
        if not isinstance(o, (np.ndarray, np.generic, float, int)):
            import cupy
            return cupy.get_array_module(o)
    return np


def _on_device(xp):
    return xp is not np and hasattr(xp, 'ElementwiseKernel')


def flops(spec, *operands):
    """Floating-point operations of one contraction: two operands, 2 x the product of every label's extent; more,
    numpy's greedy einsum_path count x 2."""
    lhs = spec.split('->')[0].split(',')
    if len(operands) <= 2:
        sizes = {}
        for sub, o in zip(lhs, operands):
            sizes.update(zip(sub, o.shape))
        return 2.0 * float(np.prod([sizes[c] for c in sizes]))
    info = np.einsum_path(spec, *[np.broadcast_to(0.0, o.shape) for o in operands], optimize='greedy')[1]
    return 2.0 * float([ln for ln in info.split('\n') if 'Optimized FLOP count' in ln][0].split(':')[1])


def scale_into(out, res, alpha=1.0, beta=0.0, xp=None):
    """out = alpha * res + beta * out (res may be a strided view); returns out. beta 0: out = res (alpha 1) or
    out = res * alpha; otherwise on a device one fused pass y = a * x + b * y, on the host out *= beta then
    out += alpha * res."""
    xp = _module(xp, (out,))
    if beta == 0.0:
        if alpha == 1.0:
            out[...] = res
        else:
            xp.multiply(res, alpha, out=out)
    elif not _on_device(xp):
        out *= beta
        out += alpha * res
    else:
        k = _AXPBY.get(xp)
        if k is None:
            k = _AXPBY[xp] = xp.ElementwiseKernel('float64 x, float64 a, float64 b', 'float64 y',
                                                  'y = a * x + b * y', 'contract_axpby')
        k(res, np.float64(alpha), np.float64(beta), out)
    return out


def contract(spec, *operands, out=None, alpha=1.0, beta=0.0, xp=None, label=None):
    """alpha * einsum(spec, *operands) (+ beta * out into `out` when given), on the array module `xp` (default:
    the operands'); operands are taken by xp.asarray."""
    xp = _module(xp, operands)
    ops = [xp.asarray(o) for o in operands]

    def run():
        res = xp.einsum(spec, *ops, optimize=True) if len(ops) > 2 else xp.einsum(spec, *ops)
        if out is None:
            return res * alpha if alpha != 1.0 else res
        return scale_into(out, res, alpha, beta, xp=xp)

    if not device_profile.active():
        return run()
    return device_profile.timed(label or 'einsum ' + spec, run, flop=lambda: flops(spec, *ops),
                                xp=xp if _on_device(xp) else None)
