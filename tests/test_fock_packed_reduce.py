"""The ranks' symmetric Fock pieces travel as their lower triangles.

`df_distribution.reduce_parts(symmetric=...)` sends a hermi=1 J, K or V_xc as
the n(n+1)/2 elements of its lower triangle and rebuilds the symmetric sum, half
the bytes of the whole matrix: over many nodes the J/K reduction is the
largest transfer of a distributed SCF cycle.

What moves. Each element is still the sum of the same partials in the same
rank order, so where every partial is exactly symmetric (pyscf's J, unpacked
from its triangle) the packed sum is the unpacked one bit for bit. K and V_xc
come out of GEMMs whose two triangles may differ in the last bit; the packed
sum takes the lower one for both, so it moves at round-off. The SCF must
still converge in the same number of cycles within its tolerances, which
`test_scf_keeps_its_cycles` checks on a hybrid and on Hartree-Fock. One rank reduces nothing and is left untouched.

Simulated ranks (threads of this process, `simulated_comm`): the wire protocol
is not tested here; the real-MPI scripts of tools/ci/heavy.txt run it.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from src.Base.factorization import df_distribution
from src.Base.factorization.df_distribution import reduce_parts
from src.Base.utils.parallel.simulated_comm import run_simulated
from tests.molecules import WATER
from tests.test_distributed_df import converge, mean_field

N = 7


def partial(rank, shape, symmetric):
    """Rank `rank`'s partial: random, symmetric where asked."""
    a = np.random.default_rng(rank).standard_normal(shape)
    return a + np.swapaxes(a, -1, -2) if symmetric else a


def counted(monkeypatch):
    """The element counts every `reduce_sum` of `reduce_parts` moved."""
    seen, reduce_sum = [], df_distribution.reduce_sum

    def spy(buf, comm):
        seen.append(buf.size)
        return reduce_sum(buf, comm)

    monkeypatch.setattr(df_distribution, 'reduce_sum', spy)
    return seen


def test_symmetric_parts_travel_as_lower_triangles(monkeypatch):
    """A flagged matrix sends its lower triangle and comes back symmetric; an
    exactly symmetric partial gives the unpacked sum bit for bit; the scalar
    and the unflagged array are reduced as before."""
    seen = counted(monkeypatch)

    def one_rank(comm):
        r = comm.Get_rank()
        args = [np.float64(r + 1.0), partial(r, (N, N), True),
                partial(r + 10, (2, N, N), True), partial(r + 20, (N, N), False)]
        packed = reduce_parts([np.copy(a) for a in args], comm,
                              symmetric=[False, True, True, False])
        whole = reduce_parts([np.copy(a) for a in args], comm)
        return packed, whole

    out = run_simulated(one_rank, 3)
    tri = N * (N + 1) // 2
    assert sorted(seen) == sorted([1 + tri + 2 * tri + N * N] * 3
                                  + [1 + N * N + 2 * N * N + N * N] * 3)
    for packed, whole in out:
        for p, w in zip(packed, whole):
            assert np.array_equal(p, w)
        assert np.array_equal(packed[1], packed[1].T)


def test_a_lopsided_partial_takes_its_lower_triangle():
    """A partial whose upper triangle is off by a bit: the packed sum is the
    unpacked sum's lower triangle, mirrored."""
    def one_rank(comm):
        a = partial(comm.Get_rank(), (N, N), True)
        a[0, N - 1] = np.nextafter(a[0, N - 1], np.inf)
        packed = reduce_parts([np.copy(a)], comm, symmetric=[True])[0]
        whole = reduce_parts([np.copy(a)], comm)[0]
        return packed, whole

    for packed, whole in run_simulated(one_rank, 2):
        low = np.tril(whole)
        assert np.array_equal(packed, low + np.tril(whole, -1).T)
        assert packed[0, N - 1] == whole[N - 1, 0]


def numpy_reduce_parts(arrays, comm, symmetric):
    """The pack by np.tril_indices and its mirror, as first written."""
    rows, cols = np.tril_indices(arrays[0].shape[-1])
    buf = np.concatenate([np.ravel(a[..., rows, cols]) if f else np.ravel(a)
                          for a, f in zip(arrays, symmetric)])
    df_distribution.reduce_sum(buf, comm)
    out, off = [], 0
    for a, f in zip(arrays, symmetric):
        if f:
            n = int(np.prod(a.shape[:-2], dtype=int)) * rows.size
            low = buf[off:off + n].reshape(a.shape[:-2] + (rows.size,))
            full = np.empty(a.shape)
            full[..., rows, cols] = low
            full[..., cols, rows] = low
            out.append(full)
        else:
            n = a.size
            out.append(buf[off:off + n].reshape(a.shape))
        off += n
    return out, buf


def test_the_c_pack_is_the_numpy_pack_bit_for_bit(monkeypatch):
    """pyscf's C pack_tril / unpack_tril move the same bits as the pack by
    np.tril_indices: the buffer each rank sends and the matrices it rebuilds,
    for a 2-, 3- and 4-index flagged array beside unflagged ones, with a
    lopsided partial among them."""
    sent = {}
    reduce_sum = df_distribution.reduce_sum

    def spy(buf, comm):
        sent[comm.Get_rank()] = np.copy(buf)
        return reduce_sum(buf, comm)

    monkeypatch.setattr(df_distribution, 'reduce_sum', spy)
    shapes = [(N, N), (2, N, N), (2, 3, N, N), (4,), ()]
    flags = [True, True, True, False, False]

    def partials(r):
        out = [np.asarray(np.random.default_rng(10 * r + k).standard_normal(s))
               for k, s in enumerate(shapes)]
        out[1][1, 0, N - 1] = np.nextafter(out[1][1, 0, N - 1], np.inf)
        return out

    def one_rank(comm):
        c = reduce_parts(partials(comm.Get_rank()), comm, symmetric=flags)
        c_sent = sent[comm.Get_rank()]
        ref, _ = numpy_reduce_parts(partials(comm.Get_rank()), comm, flags)
        return c, c_sent, ref, sent[comm.Get_rank()]

    for c, c_sent, ref, ref_sent in run_simulated(one_rank, 3):
        assert np.array_equal(c_sent, ref_sent)
        for x, y in zip(c, ref):
            assert x.shape == y.shape and np.array_equal(x, y)


def test_one_rank_is_left_alone(monkeypatch):
    """No communicator, or a world of one: the arrays come back as they went
    in, a lopsided one unsymmetrized."""
    seen = counted(monkeypatch)
    a = partial(0, (N, N), False)
    assert np.array_equal(reduce_parts([a], None, symmetric=[True])[0], a)
    out = run_simulated(lambda comm: reduce_parts([a], comm,
                                                  symmetric=[True])[0], 1)[0]
    assert np.array_equal(out, a)
    assert all(n == N * N for n in seen)


def test_a_flagged_array_must_be_square():
    with pytest.raises(ValueError):
        run_simulated(lambda comm: reduce_parts([np.zeros((2, 3))], comm,
                                                symmetric=[True]), 2)


@pytest.mark.parametrize('xc', [None, 'pbe0'])
def test_scf_keeps_its_cycles(monkeypatch, xc):
    """A distributed SCF whose J, K and V_xc travel packed (every reduction of
    a square piece at the triangle's size) converges in the cycles the
    unpacked one takes, to its energy within conv_tol, at three ranks."""
    def run(pack):
        sizes = []
        reduce_sum = df_distribution.reduce_sum

        def spy(buf, comm):
            if comm.Get_rank() == 0:
                sizes.append(buf.size)
            return reduce_sum(buf, comm)

        original = df_distribution.reduce_parts

        def unpacked(arrays, comm, symmetric=None):
            return original(arrays, comm)

        with monkeypatch.context() as m:
            m.setattr(df_distribution, 'reduce_sum', spy)
            if not pack:
                for mod in ('src.Base.factorization.distributed_df',):
                    m.setattr(sys.modules[mod], 'reduce_parts', unpacked)
            mfs = [mean_field(WATER, 'cc-pvdz', xc) for _ in range(3)]
            cycles = []

            def one_rank(comm):
                mf = mfs[comm.Get_rank()]
                out = converge(comm, mf)
                cycles.append(mf.cycles)
                return out

            out = run_simulated(one_rank, 3)
        return out, cycles, sizes

    packed, cycles_p, sizes_p = run(True)
    whole, cycles_w, sizes_w = run(False)
    nao = packed[0]['dm'].shape[-1]
    tri = nao * (nao + 1) // 2
    assert all(r['converged'] for r in packed + whole)
    assert len(set(cycles_p)) == 1 and cycles_p == cycles_w
    assert abs(packed[0]['e'] - whole[0]['e']) <= mean_field(
        WATER, 'cc-pvdz', xc).conv_tol
    # J and K together, V_xc with its two scalars: no whole square crossed
    assert sizes_p and not any(n % (nao * nao) == 0 for n in sizes_p)
    assert any(n in (2 * tri, 2 + tri) for n in sizes_p)
    assert any(n % (nao * nao) == 0 for n in sizes_w)
