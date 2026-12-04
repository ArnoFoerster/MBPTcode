"""The factor-storage protocol (`src.Base.factorization.factor_storage`).

A grid factor reaches a kernel whole, as `SlicedFactors` or as
`GridTileRows`; kernels ask `factor_storage` which, and how big, and never
test the class themselves. Two kinds of check:

  * the rule: no module of src/ outside sliced_factors.py (the classes) and
    factor_storage.py (the protocol) calls isinstance on either class, found
    in the syntax tree, with a planted call that the scan must catch;
  * the answers: each function on a whole array, a whole (X_mo, D, X_ao,
    coords) tuple, sliced factors on 2 and 3 simulated ranks and tiles, equal
    to what the class tests used to compute (shapes, rows, copies and gathers
    verbatim, so no route moves a bit).

Run: pytest tests/test_factor_storage_protocol.py
"""
import ast
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from src.Base.factorization import factor_storage as fs  # noqa: E402
from src.Base.factorization.sliced_factors import (  # noqa: E402
    GridTileRows, SlicedFactors)
from src.Base.utils.parallel.mpi_grid import contiguous_block  # noqa: E402
from src.Base.utils.parallel.simulated_comm import run_simulated  # noqa: E402

CLASSES = {'SlicedFactors', 'GridTileRows'}
OWNERS = {os.path.join('src', 'Base', 'factorization', 'sliced_factors.py'),
          os.path.join('src', 'Base', 'factorization', 'factor_storage.py')}


def class_tests(source):
    """Line numbers of isinstance calls whose class argument names one of
    CLASSES (alone or in a tuple)."""
    hits = []
    for node in ast.walk(ast.parse(source)):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == 'isinstance' and len(node.args) == 2):
            names = {n.id for n in ast.walk(node.args[1])
                     if isinstance(n, ast.Name)}
            if names & CLASSES:
                hits.append(node.lineno)
    return hits


def test_the_scan_catches_a_class_test():
    planted = ('def f(x, y):\n'
               '    return isinstance(x, SlicedFactors) or '
               'isinstance(y, (int, GridTileRows))\n')
    assert class_tests(planted) == [2, 2]
    assert class_tests('def f(x):\n    return fs.is_sliced(x)\n') == []


def test_no_module_tests_the_storage_class():
    found = {}
    for top, _, files in os.walk(os.path.join(ROOT, 'src')):
        for name in files:
            if not name.endswith('.py'):
                continue
            path = os.path.join(top, name)
            rel = os.path.relpath(path, ROOT)
            if rel in OWNERS:
                continue
            with open(path) as fh:
                hits = class_tests(fh.read())
            if hits:
                found[rel] = hits
    assert not found, ('isinstance on SlicedFactors / GridTileRows outside '
                       f'the factor-storage protocol: {found}; ask '
                       'src.Base.factorization.factor_storage instead')


def _factors(npts=23, nmo=5, naux=7, nao=6, seed=3):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((npts, nmo)), rng.standard_normal((npts, naux)),
            rng.standard_normal((npts, nao)), rng.standard_normal((npts, 3)))


def test_answers_on_whole_storage():
    X_mo, D, X_ao, coords = whole = _factors()
    assert not fs.is_sliced(X_mo) and not fs.is_sliced(whole)
    assert not fs.is_tiled(X_mo)
    assert fs.grid_size(X_mo) == len(X_mo)
    assert fs.whole_shape(X_mo, 'X_mo') == X_mo.shape
    for name, a in (('X_mo', X_mo), ('D', D), ('X_ao', X_ao)):
        assert fs.whole_shape(whole, name) == a.shape
    assert fs.on_layout(D, None) is D
    rows, r0 = fs.own_rows(X_mo, 'X_mo')
    assert rows is X_mo and r0 == 0
    assert fs.whole(D, 'D') is D
    assert fs.audit_view(X_mo) is X_mo
    assert fs.paired_factors(X_mo, D) == (X_mo, D)
    assert fs.gathers_of(X_mo) is None
    c = fs.copied(D)
    assert c is not D and np.array_equal(c, D)
    assert fs.copied([[1, 2]], float).dtype == np.float64
    tiles = fs.as_tiles(D, 5, None)
    assert fs.is_tiled(tiles) and fs.as_tiles(tiles, 5, None) is tiles
    assert np.array_equal(fs.whole(tiles), D)


@pytest.mark.parametrize('size', [2, 3])
def test_answers_on_sliced_and_tiled_storage(size):
    whole = _factors()
    X_mo, D, X_ao, coords = whole

    def rank(comm):
        f = SlicedFactors.from_whole(whole, comm)
        r0, r1 = contiguous_block(len(coords), comm.Get_rank(), size)
        out = [fs.is_sliced(f), fs.grid_size(f) == len(coords),
               fs.whole_shape(f, 'X_mo') == X_mo.shape,
               fs.whole_shape(f, 'D') == D.shape,
               fs.whole_shape(f, 'X_ao') == X_ao.shape,
               fs.on_layout(f, comm) is f, fs.audit_view(f) is f.coords,
               fs.paired_factors(f, D) is f]
        rows, first = fs.own_rows(f, 'X_mo')
        out += [first == r0, np.array_equal(rows, X_mo[r0:r1])]
        out += [np.array_equal(fs.whole(f, 'D'), D),
                fs.gathers_of(f) == {'D': 1}]
        with pytest.raises(ValueError):
            fs.on_layout(f, None)
        t = fs.as_tiles(D, 4, comm)
        c = fs.copied(t)
        out += [fs.is_tiled(t), fs.grid_size(t) == len(D),
                fs.whole_shape(t, 'D') == D.shape,
                c is not t and c.rows is not t.rows
                and np.array_equal(c.rows, t.rows) and c.mine == t.mine,
                np.array_equal(fs.whole(t), D)]
        return out

    for verdicts in run_simulated(rank, size):
        assert all(verdicts), verdicts
