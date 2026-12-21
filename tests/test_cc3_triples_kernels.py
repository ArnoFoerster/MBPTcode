"""The fused device kernels of the unique-triple CC3 passes (cc3/triples_kernels.py) give the bits of the separate
calls they replace: on CuPy (skipped without it) each kernel against its reference sequence of dfbase.hamiltonian calls
on random arrays, bit for bit; on numpy the reference sequence itself runs, so the host result is the old one by
construction (checked here against the plain formulas to rounding).

Run: python -m pytest tests/test_cc3_triples_kernels.py"""
import numpy as np
import pytest

from src.SingleReference.CC.cc3 import triples_kernels as K
from src.SingleReference.CC.cc3.triples import contravariant
from src.SingleReference.CC.dfbase.hamiltonian import accumulate, assemble, product, reciprocal

try:
    import cupy
    cupy.cuda.runtime.getDeviceCount()
except Exception:   # noqa: BLE001 -- no CuPy or no device: the GPU cases skip
    cupy = None

MODULES = ['numpy', 'cupy']
PERMS = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]


def _xp(name):
    if name == 'cupy' and cupy is None:
        pytest.skip('no CuPy device')
    return np if name == 'numpy' else cupy


def _host(x):
    return x.get() if hasattr(x, 'get') else x


@pytest.mark.parametrize('name', MODULES)
@pytest.mark.parametrize('nparts', [1, 6, 12])
def test_difference_sum_bits(name, nparts):
    xp = _xp(name)
    rng = np.random.default_rng(nparts)
    vt = 7
    f = [xp.asarray(rng.standard_normal((vt,) * 3)) for _ in range(nparts)]
    g = [xp.asarray(rng.standard_normal((vt,) * 3)) for _ in range(nparts)]
    axes = [PERMS[p % 6] for p in range(nparts)]
    # reference: the old device sequence (f -= g per part, then one assemble of the transposes)
    fr = [x.copy() for x in f]
    for a, b in zip(fr, g):
        accumulate(a, [(-1.0, b)])
    ref = assemble(xp.empty((vt,) * 3), [(1.0, a.transpose(ax)) for a, ax in zip(fr, axes)])
    out = K.difference_sum(xp.empty((vt,) * 3), [(a.copy(), b, ax) for a, b, ax in zip(f, g, axes)])
    assert np.array_equal(_host(out), _host(ref))
    plain = sum((_host(a) - _host(b)).transpose(ax) for a, b, ax in zip(f, g, axes))
    assert np.allclose(_host(out), plain, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize('name', MODULES)
@pytest.mark.parametrize('orders', [1, 3])
def test_contravariant_powers_bits(name, orders):
    xp = _xp(name)
    rng = np.random.default_rng(orders)
    vt = 6
    v = xp.asarray(rng.standard_normal((vt,) * 3))
    dabc = xp.asarray(rng.uniform(1.0, 3.0, (vt,) * 3))
    shift = 0.3 + 0.1 + 0.05
    ref = xp.empty((orders, vt, vt, vt))
    d = reciprocal(xp.empty_like(dabc), shift, dabc)
    contravariant(v, out=ref[0])
    product(ref[0], ref[0], d)
    for n in range(1, orders):
        product(ref[n], ref[n - 1], d)
    out = K.contravariant_powers(xp.empty((orders, vt, vt, vt)), v, shift, dabc)
    assert np.array_equal(_host(out), _host(ref))


@pytest.mark.parametrize('name', MODULES)
def test_difference_add_makes_the_difference_sum(name):
    xp = _xp(name)
    rng = np.random.default_rng(5)
    m, vt = 3, 5
    f = [xp.asarray(rng.standard_normal((m,) + (vt,) * 3)) for _ in range(4)]
    g = [xp.asarray(rng.standard_normal((m,) + (vt,) * 3)) for _ in range(4)]
    axes = [(0,) + tuple(1 + q for q in PERMS[p]) for p in (0, 3, 5, 1)]
    ref = K.difference_sum(xp.empty((m,) + (vt,) * 3), [(a.copy(), b, ax) for a, b, ax in zip(f, g, axes)])
    out = xp.empty((m,) + (vt,) * 3)
    for p, (a, b, ax) in enumerate(zip(f, g, axes)):
        K.difference_add(out, a.copy(), b, ax, p == 0)
    assert np.array_equal(_host(out), _host(ref))


@pytest.mark.parametrize('name', MODULES)
def test_contravariant_powers_batched_bits(name):
    xp = _xp(name)
    rng = np.random.default_rng(6)
    m, k, vt = 4, 3, 6
    v = xp.asarray(rng.standard_normal((m,) + (vt,) * 3))
    dabc = xp.asarray(rng.uniform(1.0, 3.0, (vt,) * 3))
    shifts = list(rng.standard_normal(m))
    ref = xp.empty((m, k) + (vt,) * 3)
    for t in range(m):
        K.contravariant_powers(ref[t], v[t].copy(), shifts[t], dabc)
    out = K.contravariant_powers_batched(xp.empty((m, k) + (vt,) * 3), v, shifts, dabc)
    assert np.array_equal(_host(out), _host(ref))


@pytest.mark.parametrize('name', MODULES)
@pytest.mark.parametrize('trans', [(False, False), (True, False), (False, True)])
def test_gemm_batched_equals_one_product_per_entry(name, trans):
    """Each entry to rounding (cuBLAS may pick another kernel for a batched call: equal bits are not required)."""
    xp = _xp(name)
    rng = np.random.default_rng(7)
    big_a = xp.asarray(rng.standard_normal((5, 9, 11)))
    big_b = xp.asarray(rng.standard_normal((4, 11, 9)))
    ta, tb = trans
    a = [big_a[e % 5] if not ta else big_a[e % 5].T.copy() for e in range(7)]
    b = [big_b[e % 4] if not tb else big_b[e % 4].T.copy() for e in range(7)]
    out = K.gemm_batched(xp.empty((7, 9, 9)), a, b, trans_a=ta, trans_b=tb)
    for e in range(7):
        ref = (a[e].T if ta else a[e]) @ (b[e].T if tb else b[e])
        assert np.allclose(_host(out[e]), _host(ref), rtol=1e-13, atol=1e-12)
    # a matrix-vector entry (N = 1, a column of unit row stride)
    v = xp.asarray(rng.standard_normal(11))
    out = K.gemm_batched(xp.empty((2, 9, 1)), [big_a[0], big_a[1]], [v.reshape(11, 1)] * 2)
    assert np.allclose(_host(out[1, :, 0]), _host(big_a[1] @ v), rtol=1e-13, atol=1e-12)


@pytest.mark.parametrize('name', MODULES)
@pytest.mark.parametrize('c', [1.0, -1.0, 0.5])
def test_scatter_add_adds_in_list_order(name, c):
    xp = _xp(name)
    rng = np.random.default_rng(8)
    n, no, nv, vt = 2, 4, 6, 5
    y0 = rng.standard_normal((n, no, no, nv, nv))
    keys = [(1, 2), (0, 3), (1, 2), (3, 3), (1, 2)]
    for make in (lambda y: [y[:, p, q, :vt] for p, q in keys],
                 lambda y: [y[:, :, q, :vt, :vt].transpose(0, 2, 3, 1) for _, q in keys]):
        src = rng.standard_normal((len(keys),) + make(y0)[0].shape)
        ref = y0.copy()
        for view, x in zip(make(ref), src):
            if c == 1:
                view += x
            elif c == -1:
                view -= x
            else:
                view += c * x
        y = xp.asarray(y0)
        K.scatter_add(y, make(y), c, xp.asarray(src))
        assert np.array_equal(_host(y), ref)


@pytest.mark.parametrize('name', MODULES)
@pytest.mark.parametrize('coefs', [(1.0,), (1.0, -1.0), (-1.0, 1.0, 0.5)])
def test_add_sum_bits(name, coefs):
    """add_sum: out += (sum c x)^T with the bits of assemble into a work array and accumulate (device: one kernel)."""
    xp = _xp(name)
    rng = np.random.default_rng(len(coefs))
    m, vt = 3, 5
    xs = [xp.asarray(rng.standard_normal((m,) + (vt,) * 3)) for _ in coefs]
    out0 = xp.asarray(rng.standard_normal((m,) + (vt,) * 3))
    axes = (0, 2, 3, 1)
    terms = list(zip(coefs, xs))
    ref = accumulate(out0.copy(), [(1.0, assemble(xp.empty_like(xs[0]), terms).transpose(axes))])
    out = K.add_sum(out0.copy(), terms, axes)
    assert np.array_equal(_host(out), _host(ref))


@pytest.mark.parametrize('name', MODULES)
def test_antisymmetrized_product_bits(name):
    """antisymmetrized_product: (x - x^T) * d with the bits of assemble and product."""
    xp = _xp(name)
    rng = np.random.default_rng(5)
    x, d = (xp.asarray(rng.standard_normal((3, 6, 6, 6))) for _ in range(2))
    ref = product(*(lambda y: (y, y))(assemble(xp.empty_like(x), [(1.0, x), (-1.0, x.transpose(0, 2, 1, 3))])), d)
    out = K.antisymmetrized_product(xp.empty_like(x), x, (0, 2, 1, 3), d)
    assert np.array_equal(_host(out), _host(ref))


@pytest.mark.parametrize('name', MODULES)
@pytest.mark.parametrize('orders', [1, 3])
@pytest.mark.parametrize('coefs', [(1.0,), (-1.0, 1.0), (1.0, -1.0, 0.5)])
def test_combined_powers_bits(name, orders, coefs):
    """combined_powers: the combination and its Taylor orders with the bits of assemble and the product chain."""
    xp = _xp(name)
    rng = np.random.default_rng(orders + len(coefs))
    m, vt = 2, 5
    xs = [xp.asarray(rng.standard_normal((m,) + (vt,) * 3)).transpose(0, *(1 + q for q in PERMS[i])) for i, _ in
          enumerate(coefs)]
    d = xp.asarray(rng.standard_normal((m,) + (vt,) * 3))
    terms = list(zip(coefs, xs))
    ref = xp.empty((m, orders) + (vt,) * 3)
    assemble(ref[:, 0], terms)
    for n in range(1, orders):
        product(ref[:, n], ref[:, n - 1], d)
    out = K.combined_powers(xp.empty((m, orders) + (vt,) * 3), terms, d)
    assert np.array_equal(_host(out), _host(ref))


@pytest.mark.parametrize('name', MODULES)
def test_gemm_batched_adds_into_out(name):
    """gemm_batched with alpha, beta: out = alpha a b + beta out per entry (to rounding; alpha 1, beta 0 the plain
    product)."""
    xp = _xp(name)
    rng = np.random.default_rng(9)
    a = [xp.asarray(rng.standard_normal((4, 6))) for _ in range(3)]
    b = [xp.asarray(rng.standard_normal((6, 5))) for _ in range(3)]
    c0 = rng.standard_normal((3, 4, 5))
    out = K.gemm_batched(xp.asarray(c0.copy()), a, b, alpha=-1.0, beta=1.0)
    plain = c0 - np.stack([_host(x) @ _host(y) for x, y in zip(a, b)])
    assert np.allclose(_host(out), plain, rtol=1e-13, atol=1e-13)
