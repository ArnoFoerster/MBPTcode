"""Fused device kernels of the unique-triple CC3 passes (cc3/triples.py) on CuPy arrays.

Each kernel does per element exactly what the sequence of separate calls it replaces did (the same operations in the
same order, compiled without FMA contraction), so a device pass gets the same bits with fewer launches and fewer passes
over the v^3 arrays; on any other array module (numpy, the tests' strict stand-in) the reference sequence itself runs.

- difference_sum(out, parts): out = sum_p (f_p - g_p).transpose(inv_p), the V build of a triple (each f - g rounded
  first, then added in part order: accumulate(f, [(-1, g)]) and one assemble, as before);
- contravariant_powers(out, v, shift, dabc): out[n] = u * d^(n+1), u = contravariant(v), d = 1 / (shift - dabc), the
  folded or ground-state triples of a triple (contravariant, reciprocal and the product chain, as before);
  contravariant_powers_batched the same for a stack of triples, one shift each;
- difference_add(out, f, g, axes, first): the same V build one part at a time (out = (f - g)^T, then out += (f - g)^T:
  the same sums as difference_sum, two work arrays instead of one pair per part).

- add_sum(out, terms, axes): out += (sum_p c_p x_p).transpose(axes), the sum as assemble makes it (rounded per
  term), then one add: the bits of assemble into a work array and accumulate, without the work array;
- antisymmetrized_product(out, x, axes, d): out = (x - x.transpose(axes)) * d, the bits of assemble and product;
- combined_powers(out, terms, d): out[:, 0] = sum_p c_p x_p (assemble), out[:, n] = out[:, n-1] * d (product), the
  combination of a triple's orderings and its Taylor orders in one pass.

Batched passes (several triples per launch; the GEMM bits may differ from one cuBLAS call per matrix):
- gemm_batched(out, a_list, b_list, alpha, beta): out[e] = alpha a_e @ b_e + beta out[e] by one cuBLAS pointer-array
  call (no gathers); beta = 1 adds a product into out within the GEMM (the bits of a separate add may differ);
- scatter_add(target, views, c, src): views[e] += c src[e] (views of target, all of one shape and strides), one kernel
  that adds the entries in list order (no race between entries that hit the same view).
"""
import numpy as np

from src.Base.utils.device import is_device_array as is_cupy  # noqa: F401 -- cc3.triples reads it here
from src.SingleReference.CC.dfbase.hamiltonian import accumulate, assemble, product, reciprocal

_KERNELS = {}
# the contravariant combination: (coefficient, axes) of t, in assemble's term order
CONTRAVARIANT = ((4.0, (0, 1, 2)), (-2.0, (0, 2, 1)), (-2.0, (2, 1, 0)), (-2.0, (1, 0, 2)), (1.0, (1, 2, 0)),
                 (1.0, (2, 0, 1)))


def _cupy_float64(*arrays):
    return all(is_cupy(x) and x.dtype == np.float64 for x in arrays)


def difference_sum(out, parts):
    """out = sum over parts [(f, g, axes)] of (f - g).transpose(axes) (f, g of out's shape before the transpose): per
    element s = f0 - g0, then s = s + (f_p - g_p), the bits of accumulate(f, [(-1, g)]) per part followed by
    assemble(out, [(1, f.transpose(axes))]). f is left as it was on a device (one fused kernel); elsewhere f is
    overwritten by f - g (the reference sequence). Returns out."""
    if not parts:
        out.fill(0.0)
        return out
    arrays = [x for f, g, _ in parts for x in (f, g)]
    if not _cupy_float64(out, *arrays):
        for f, g, _ in parts:
            accumulate(f, [(-1.0, g)])
        return assemble(out, [(1.0, f.transpose(axes)) for f, _, axes in parts])
    import cupy
    n = len(parts)
    kernel = _KERNELS.get(('dsum', n))
    if kernel is None:
        ins = ', '.join(f'float64 f{p}, float64 g{p}' for p in range(n))
        body = ['double s = f0 - g0;'] + [f'double d{p} = f{p} - g{p}; s = s + d{p};' for p in range(1, n)]
        kernel = cupy.ElementwiseKernel(ins, 'float64 o', ' '.join(body + ['o = s;']), f'cc3_dsum_{n}',
                                        options=('--fmad=false',))
        _KERNELS[('dsum', n)] = kernel
    kernel(*[x.transpose(axes) for f, g, axes in parts for x in (f, g)], out)
    return out


def contravariant_powers(out, v, shift, dabc):
    """out[n] = u d^(n+1) for n < len(out), u = 4 v_abc - 2 (v_acb + v_cba + v_bac) + v_bca + v_cab, d = 1 / (shift -
    dabc) (shift a number): the bits of contravariant(v, out[0]), d = reciprocal(shift, dabc), product(out[0], out[0],
    d) and product(out[n], out[n-1], d). v (vt, vt, vt), out (m, vt, vt, vt). Returns out."""
    m = out.shape[0]
    if not _cupy_float64(out, v, dabc):
        d = reciprocal(np.empty_like(dabc), shift, dabc)
        assemble(out[0], [(c, v.transpose(axes)) for c, axes in CONTRAVARIANT])
        product(out[0], out[0], d)
        for n in range(1, m):
            product(out[n], out[n - 1], d)
        return out
    import cupy
    kernel = _KERNELS.get('cpow')
    if kernel is None:
        kernel = cupy.RawKernel(_CPOW_SOURCE, 'cc3_contravariant_powers', options=('--fmad=false',))
        _KERNELS['cpow'] = kernel
    vt = v.shape[0]
    if not (v.flags.c_contiguous and out.flags.c_contiguous and dabc.flags.c_contiguous and v.shape == (vt,) * 3
            and out.shape[1:] == v.shape and dabc.shape == v.shape):
        raise ValueError('contravariant_powers takes C-contiguous (vt, vt, vt) arrays')
    total = vt ** 3
    threads = 256
    kernel(((total + threads - 1) // threads,), (threads,),
           (v, dabc, out, np.float64(shift), np.int64(vt), np.int64(m)))
    return out


def difference_add(out, f, g, axes, first):
    """out = (f - g).transpose(axes) (first) or out += (f - g).transpose(axes): per element d = f - g rounded, then o = d
    or o = o + d, so a sequence of calls makes the sums of difference_sum. f is overwritten by f - g off a device."""
    if not _cupy_float64(out, f, g):
        accumulate(f, [(-1.0, g)])
        return (assemble if first else accumulate)(out, [(1.0, f.transpose(axes))])
    import cupy
    kernel = _KERNELS.get(('dadd', first))
    if kernel is None:
        body = 'o = f - g;' if first else 'double d = f - g; o = o + d;'
        kernel = cupy.ElementwiseKernel('float64 f, float64 g', 'float64 o', body, f'cc3_dadd_{int(first)}',
                                        options=('--fmad=false',))
        _KERNELS[('dadd', first)] = kernel
    kernel(f.transpose(axes), g.transpose(axes), out)
    return out


def contravariant_powers_batched(out, v, shifts, dabc):
    """contravariant_powers of each triple t of a stack: out[t, n] = u_t d_t^(n+1), d_t = 1 / (shifts[t] - dabc); v
    (m, vt, vt, vt), out (m, k, vt, vt, vt), shifts a host sequence of m numbers. Returns out."""
    m, k = out.shape[:2]
    if not _cupy_float64(out, v, dabc):
        for t in range(m):
            contravariant_powers(out[t], v[t], shifts[t], dabc)
        return out
    import cupy
    kernel = _KERNELS.get('cpowb')
    if kernel is None:
        kernel = cupy.RawKernel(_CPOW_SOURCE, 'cc3_contravariant_powers_batched', options=('--fmad=false',))
        _KERNELS['cpowb'] = kernel
    vt = v.shape[1]
    if not (v.flags.c_contiguous and out.flags.c_contiguous and dabc.flags.c_contiguous and v.shape == (m,) + (vt,) * 3
            and out.shape[2:] == v.shape[1:] and dabc.shape == v.shape[1:]):
        raise ValueError('contravariant_powers_batched takes C-contiguous stacks of (vt, vt, vt) arrays')
    sh = cupy.asarray(np.asarray(shifts, dtype=np.float64))
    total = m * vt ** 3
    threads = 256
    kernel(((total + threads - 1) // threads,), (threads,), (v, dabc, out, sh, np.int64(vt), np.int64(k), np.int64(m)))
    return out


def gemm_batched(out, a_list, b_list, trans_a=False, trans_b=False, alpha=1.0, beta=0.0):
    """out[e] = alpha op(a_e) @ op(b_e) + beta out[e] for every e (op the transpose with trans_*): a_e, b_e 2-D
    row-major matrices (unit column stride; one shape and row stride per list), out (E, M, N) C-contiguous. One cuBLAS
    dgemmBatched call on CuPy arrays (pointer arrays, no gathered copies); np.matmul per entry elsewhere (alpha = 1,
    beta = 0: the product alone, as before). Returns out."""
    n_e = len(a_list)
    if not n_e:
        return out
    if not (is_cupy(out) and all(is_cupy(x) for x in a_list) and all(is_cupy(x) for x in b_list)):
        for e in range(n_e):
            a, b = a_list[e], b_list[e]
            y = np.matmul(a.T if trans_a else a, b.T if trans_b else b)
            if alpha == 1.0 and beta == 0.0:
                out[e] = y
            else:
                out[e] = alpha * y + (beta * out[e] if beta else 0.0)
        return out
    import cupy
    from cupy_backends.cuda.libs import cublas
    m_rows, n_cols = out.shape[1], out.shape[2]
    a0, b0 = a_list[0], b_list[0]
    k_sum = a0.shape[0] if trans_a else a0.shape[1]
    for lst, ref in ((a_list, a0), (b_list, b0)):
        for x in lst:
            if (x.dtype != np.float64 or x.ndim != 2 or x.shape != ref.shape or x.strides[0] != ref.strides[0]
                    or (x.shape[1] > 1 and x.strides[1] != 8)):
                raise ValueError('gemm_batched takes float64 row-major matrices of one shape and row stride')
    if (out.dtype != np.float64 or not out.flags.c_contiguous or out.shape[0] < n_e
            or (b0.shape[1] if not trans_b else b0.shape[0]) != n_cols
            or (a0.shape[0] if not trans_a else a0.shape[1]) != m_rows
            or (b0.shape[0] if not trans_b else b0.shape[1]) != k_sum):
        raise ValueError('gemm_batched: output or inner dimensions do not match')
    lda, ldb = max(1, a0.strides[0] // 8), max(1, b0.strides[0] // 8)
    step = m_rows * n_cols * 8
    ptrs = np.empty(3 * n_e, dtype=np.uint64)
    ptrs[:n_e] = [x.data.ptr for x in b_list]
    ptrs[n_e:2 * n_e] = [x.data.ptr for x in a_list]
    ptrs[2 * n_e:] = out.data.ptr + step * np.arange(n_e, dtype=np.uint64)
    dev = cupy.asarray(ptrs)
    handle = cupy.cuda.device.get_cublas_handle()
    cublas.setStream(handle, cupy.cuda.get_current_stream().ptr)
    mode = cublas.getPointerMode(handle)
    cublas.setPointerMode(handle, cublas.CUBLAS_POINTER_MODE_HOST)
    one, zero = np.array(float(alpha)), np.array(float(beta))
    op = (cublas.CUBLAS_OP_N, cublas.CUBLAS_OP_T)
    # row-major C = op(A) op(B) is column-major C^T = op(B)^T op(A)^T
    try:
        cublas.dgemmBatched(handle, op[trans_b], op[trans_a], n_cols, m_rows, k_sum, one.ctypes.data, dev.data.ptr,
                            ldb, dev.data.ptr + 8 * n_e, lda, zero.ctypes.data, dev.data.ptr + 16 * n_e, n_cols, n_e)
    finally:
        cublas.setPointerMode(handle, mode)
    # the pointer array stays referenced until the next call on this stream has been queued after it
    _KEPT.append(dev)
    del _KEPT[:-4]
    return out


_KEPT = []


def _kinds(terms):
    """Per term of an assemble-style sum: 'p' (c = 1), 'm' (c = -1), 'c' (another c); the first term is x0 c0 unless
    c0 = 1, as assemble does it."""
    kinds = tuple('p' if c == 1 else 'm' if c == -1 else 'c' for c, _ in terms)
    return kinds if kinds[0] != 'm' else ('c',) + kinds[1:]


def _sum_body(kinds):
    """CUDA statements leaving s = the assemble-style sum of x0 .. (coefficients c<i> where kind 'c'), the operations
    of the fused kernels of dfbase/hamiltonian.py in term order."""
    body = [f'double s = x0{" * c0" if kinds[0] == "c" else ""};']
    for i, k in enumerate(kinds[1:], 1):
        body.append(f's = s + x{i};' if k == 'p' else f's = s - x{i};' if k == 'm' else
                    f'double t{i} = c{i} * x{i}; s = s + t{i};')
    return body


def _sum_kernel(name, kinds, extra_in, outs, tail):
    """A cached elementwise kernel: inputs x<i> (and c<i> for kind 'c', then extra_in), the sum s of _sum_body, then
    tail; outputs outs; compiled without FMA contraction."""
    import cupy
    key = (name, kinds, len(outs))
    kernel = _KERNELS.get(key)
    if kernel is None:
        ins = [f'float64 x{i}' for i in range(len(kinds))] + [f'float64 c{i}' for i, k in enumerate(kinds) if k == 'c']
        kernel = cupy.ElementwiseKernel(', '.join(ins + list(extra_in)), ', '.join(f'float64 {o}' for o in outs),
                                        ' '.join(_sum_body(kinds) + tail), f'cc3_{name}_{"".join(kinds)}_{len(outs)}',
                                        options=('--fmad=false',))
        _KERNELS[key] = kernel
    return kernel


def _coefficients(terms, kinds):
    return [float(c) for (c, _), k in zip(terms, kinds) if k == 'c']


def _shares(out, arrays):
    import cupy
    return any(cupy.may_share_memory(out, x) for x in arrays)


def add_sum(out, terms, axes):
    """out += (sum over terms [(c, x)] of c x).transpose(axes), x of one shape: the bits of assemble(w, terms) and
    accumulate(out, [(1, w.transpose(axes))]) for a work array w, which a device does not make (one kernel: the sum
    per element as assemble rounds it, then o + s). Returns out."""
    arrays = [x for _, x in terms]
    if not _cupy_float64(out, *arrays) or _shares(out, arrays):
        w = assemble(np.empty_like(arrays[0]), terms)
        return accumulate(out, [(1.0, w.transpose(axes))])
    kinds = _kinds(terms)
    _sum_kernel('addsum', kinds, (), ('o',), ['double r = o; r = r + s; o = r;'])(
        *[x.transpose(axes) for x in arrays], *_coefficients(terms, kinds), out)
    return out


def antisymmetrized_product(out, x, axes, d):
    """out = (x - x.transpose(axes)) * d: the bits of assemble(out, [(1, x), (-1, x.transpose(axes))]) and
    product(out, out, d), one kernel on a device. Returns out."""
    if not _cupy_float64(out, x, d) or _shares(out, [x, d]):
        assemble(out, [(1.0, x), (-1.0, x.transpose(axes))])
        return product(out, out, d)
    _sum_kernel('antiprod', ('p', 'm'), ('float64 d',), ('o',), ['o = s * d;'])(x, x.transpose(axes), d, out)
    return out


def combined_powers(out, terms, d):
    """out[:, 0] = sum over terms [(c, x)] of c x (assemble), out[:, n] = out[:, n-1] * d for the further orders n
    (product): out (m, orders, ...), x and d (m, ...). The bits of assemble and the product chain, one kernel on a
    device (each order's product from the rounded order before it). Returns out."""
    arrays = [x for _, x in terms]
    orders = out.shape[1]
    if not _cupy_float64(out, d, *arrays) or _shares(out, arrays + [d]):
        assemble(out[:, 0], terms)
        for n in range(1, orders):
            product(out[:, n], out[:, n - 1], d)
        return out
    kinds = _kinds(terms)
    outs = [f'o{n}' for n in range(orders)]
    tail = ['o0 = s;'] + ['double p = s;'] * (orders > 1) + [f'p = p * d; o{n} = p;' for n in range(1, orders)]
    _sum_kernel('combpow', kinds, ('float64 d',), outs, tail)(*arrays, *_coefficients(terms, kinds), d,
                                                           *[out[:, n] for n in range(orders)])
    return out


def scatter_add(target, views, c, src):
    """views[e] += c src[e] in the order of the list (c = 1: o + x, -1: o - x, else o + (c x) with the product rounded,
    the bits of _into per view): views are views of target of one shape (at most 4 axes) and strides, two of them
    either the same view or disjoint; src (E, *shape) C-contiguous. One kernel on CuPy arrays, a loop elsewhere."""
    n_e = len(views)
    if not n_e:
        return target
    if not _cupy_float64(target, src):
        for e, view in enumerate(views):
            x = src[e]
            if c == 1:
                view += x
            elif c == -1:
                view -= x
            else:
                view += c * x
        return target
    import cupy
    shape, strides = views[0].shape, views[0].strides
    if len(shape) > 4 or not src.flags.c_contiguous or src.shape[1:] != shape:
        raise ValueError('scatter_add takes views of up to 4 axes and a C-contiguous source stack')
    base = target.data.ptr
    offs = np.empty(n_e, dtype=np.int64)
    for e, view in enumerate(views):
        if view.shape != shape or view.strides != strides:
            raise ValueError('scatter_add views differ in shape or strides')
        offs[e] = (view.data.ptr - base) // 8
    dims = (1,) * (4 - len(shape)) + tuple(shape)
    st = (0,) * (4 - len(shape)) + tuple(x // 8 for x in strides)
    kernel = _KERNELS.get('scatter')
    if kernel is None:
        kernel = cupy.RawKernel(_SCATTER_SOURCE, 'cc3_scatter_add', options=('--fmad=false',))
        _KERNELS['scatter'] = kernel
    mode = 0 if c == 1 else 1 if c == -1 else 2
    size = int(np.prod(dims))
    threads = 256
    kernel(((size + threads - 1) // threads,), (threads,),
           (target, src, cupy.asarray(offs), np.int64(n_e), *(np.int64(x) for x in dims),
            *(np.int64(x) for x in st), np.float64(c), np.int32(mode)))
    return target


# one thread per element position of a view; the entries in order (an entry's add waits for the one before it)
_SCATTER_SOURCE = r'''
extern "C" __global__ void cc3_scatter_add(double* y, const double* x, const long long* off, long long ne,
                                           long long n0, long long n1, long long n2, long long n3,
                                           long long s0, long long s1, long long s2, long long s3, double c, int mode) {
    long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long size = n0 * n1 * n2 * n3;
    if (e >= size) return;
    long long i3 = e % n3, i2 = (e / n3) % n2, i1 = (e / (n3 * n2)) % n1, i0 = e / (n3 * n2 * n1);
    long long pos = i0 * s0 + i1 * s1 + i2 * s2 + i3 * s3;
    for (long long k = 0; k < ne; ++k) {
        double v = x[k * size + e];
        double* o = y + off[k] + pos;
        if (mode == 0) { *o = *o + v; }
        else if (mode == 1) { *o = *o - v; }
        else { double t = c * v; *o = *o + t; }
    }
}
'''


# one thread per (a, b, c): reads v at the six transposes, writes out[0..m-1]; the operations of the separate kernels
# in their order: assemble's s = v * 4, then s + (-2 * v') (the product rounded first) ... s + v', then d = shift - D,
# d = 1 / d, and the product chain
_CPOW_SOURCE = r'''
extern "C" __global__ void cc3_contravariant_powers(const double* v, const double* dabc, double* out, double shift,
                                                    long long vt, long long m) {
    long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n3 = vt * vt * vt;
    if (e >= n3) return;
    long long c = e % vt, b = (e / vt) % vt, a = e / (vt * vt);
    double s = v[(a * vt + b) * vt + c] * 4.0;
    double t;
    t = -2.0 * v[(a * vt + c) * vt + b]; s = s + t;
    t = -2.0 * v[(c * vt + b) * vt + a]; s = s + t;
    t = -2.0 * v[(b * vt + a) * vt + c]; s = s + t;
    s = s + v[(c * vt + a) * vt + b];
    s = s + v[(b * vt + c) * vt + a];
    double d = shift - dabc[e];
    d = 1.0 / d;
    double u = s * d;
    out[e] = u;
    for (long long k = 1; k < m; ++k) {
        u = u * d;
        out[k * n3 + e] = u;
    }
}

extern "C" __global__ void cc3_contravariant_powers_batched(const double* v0, const double* dabc, double* out0,
                                                            const double* shifts, long long vt, long long m,
                                                            long long nt) {
    long long g = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n3 = vt * vt * vt;
    if (g >= nt * n3) return;
    long long t = g / n3, e = g % n3;
    const double* v = v0 + t * n3;
    double* out = out0 + t * m * n3;
    long long c = e % vt, b = (e / vt) % vt, a = e / (vt * vt);
    double s = v[(a * vt + b) * vt + c] * 4.0;
    double r;
    r = -2.0 * v[(a * vt + c) * vt + b]; s = s + r;
    r = -2.0 * v[(c * vt + b) * vt + a]; s = s + r;
    r = -2.0 * v[(b * vt + a) * vt + c]; s = s + r;
    s = s + v[(c * vt + a) * vt + b];
    s = s + v[(b * vt + c) * vt + a];
    double d = shifts[t] - dabc[e];
    d = 1.0 / d;
    double u = s * d;
    out[e] = u;
    for (long long k = 1; k < m; ++k) {
        u = u * d;
        out[k * n3 + e] = u;
    }
}
'''
