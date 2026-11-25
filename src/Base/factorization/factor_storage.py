"""How a separable factor is stored, asked in one place.

A grid factor (X_mo, D or X_ao, (M, ncol)) reaches a kernel in one of three
storages: a whole array (serially, or replicated); `SlicedFactors`, this
rank's contiguous grid rows of all three, standing for the factorization;
or `GridTileRows`, this rank's fixed tiles of one grid array, an adjoint's
output partition. A kernel asks the questions below and never tests the
class itself, so a new storage is one more branch here and nowhere else
(tests/test_factor_storage_protocol.py holds every other module to that).

Every answer moves or names arrays and computes nothing: a route that reads
the protocol is the same bits as one that tested the class.
"""
import numpy as np

from src.Base.factorization.sliced_factors import (GridTileRows, SlicedFactors,
                                                   whole_factor)


def is_sliced(f):
    """Whether `f` is `SlicedFactors`: the factorization as this rank's grid
    rows, read by the rows kernels instead of the whole-array ones."""
    return isinstance(f, SlicedFactors)


def is_tiled(a):
    """Whether `a` is `GridTileRows`: this rank's fixed tiles of one grid
    array."""
    return isinstance(a, GridTileRows)


def grid_size(f):
    """The number of grid points of a whole array, sliced factors or tiles."""
    if isinstance(f, (SlicedFactors, GridTileRows)):
        return f.npts
    return len(f)


_POSITION = {'X_mo': 0, 'D': 1, 'X_ao': 2}


def whole_shape(f, name):
    """The whole shape (M, ncol) of the factor `name` ('X_mo', 'D' or 'X_ao')
    of `f`, without gathering it: sliced factors' grid by the columns of their
    `name`, the `name` entry of a whole (X_mo, D, X_ao, coords) tuple, or an
    array's or tiles' own shape."""
    if isinstance(f, SlicedFactors):
        return (f.npts, getattr(f, name).shape[1])
    if isinstance(f, (tuple, list)):
        f = f[_POSITION[name]]
    return tuple(np.shape(f))


def grid_rows(f, name, r0, r1):
    """Rows [r0, r1) of the factor `name` ('X_mo', 'D' or 'X_ao') of `f` on
    every rank: an array's own rows (a view), or sliced factors' rows moved
    verbatim from their owners (`SlicedFactors.rows_of`, a collective every
    rank calls with the same range). The same bits either way."""
    if isinstance(f, SlicedFactors):
        return f.rows_of(name, r0, r1)
    return f[r0:r1]


def on_layout(f, comm):
    """`f`, refused if it is sliced factors cut for another rank layout than
    `comm`'s (`SlicedFactors.require`); any other storage as it is."""
    if isinstance(f, SlicedFactors):
        return f.require(comm)
    return f


def own_rows(f, name):
    """(this rank's rows of the factor `name`, the grid index of the first):
    sliced factors' own `contiguous_block`, or a whole array from row 0."""
    if isinstance(f, SlicedFactors):
        return getattr(f, name), f.rows[0]
    return f, 0


def whole(a, name=None):
    """`a` as a whole array: sliced factors' `name` gathered once
    (`whole_factor`), tiles gathered (`GridTileRows.gather`), an array as it
    is."""
    if isinstance(a, GridTileRows):
        return a.gather()
    return whole_factor(a, name)


def audit_view(f):
    """What an agreement audit digests of a factor: the array, or the grid
    points of sliced factors (their rows are this rank's alone)."""
    return f.coords if isinstance(f, SlicedFactors) else f


def paired_factors(x_mo, d):
    """The factors a GW or BSE kernel takes: sliced factors stand for both
    (their rows carry D), whole ones are the pair (x_mo, d)."""
    return x_mo if isinstance(x_mo, SlicedFactors) else (x_mo, d)


def gathers_of(f):
    """{name: count} of the whole-array gathers sliced factors served, None
    for any other storage."""
    return dict(f.gathers) if isinstance(f, SlicedFactors) else None


def copied(a, dtype=None):
    """A fresh copy of tiles (same layout) or of an array (`np.array`, in
    `dtype` if given), to accumulate into."""
    if isinstance(a, GridTileRows):
        return GridTileRows(a.rows.copy(), a.npts, a.block, a.comm)
    return np.array(a, dtype=dtype, copy=True)


def as_tiles(a, block, comm):
    """`a` as `GridTileRows` in tiles of `block`: tiles as they are, a whole
    array cut to this rank's tiles verbatim."""
    if isinstance(a, GridTileRows):
        return a
    return GridTileRows.from_whole(np.asarray(a), block, comm)
