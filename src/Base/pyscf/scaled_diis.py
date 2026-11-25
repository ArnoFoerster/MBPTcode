"""pyscf's CDIIS with its extrapolation solved on a scaled DIIS matrix.

pyscf solves the bordered DIIS equations

    [0  1^T] [lambda]   [1]
    [1  B  ] [  c   ] = [0],   B_ij = <e_i, e_j>,

and drops the eigenvalues of the whole bordered matrix below an ABSOLUTE 1e-14
(`lib.diis.DIIS.extrapolate`). The border is of order one while B scales with
the square of the error norm: once the error vectors fall below about 1e-7,
every eigenvalue that belongs to B lies under that cut, and the extrapolation
keeps only the two border directions, which average the stored Fock matrices
with equal weights. A loop run to the orbital gradients a force asks for
(1e-9 to 1e-11) then spends its last decades on that average, linearly and
slowly, on a matrix graded from one to 1e-38, which LAPACK's dsyevr (scipy's
`eigh`) can refuse with "Internal Error".

The coefficients c do not change when B is multiplied by a constant (lambda
takes the factor). `scaled_extrapolate` divides B by its largest diagonal
element before the solve, so the cut is relative to the scale of the errors
actually stored: a direction is dropped where it is linearly dependent on the
others to DIIS_RELATIVE_LINDEP, not where the errors happen to be small. Above
the cut the solve is pyscf's (`numpy.linalg.solve` on the scaled matrix), and
the extrapolated vector is summed in pyscf's order.
"""
import numpy as np
from pyscf.lib import diis as lib_diis, misc
from pyscf.scf import diis as scf_diis

from src.Base.numerics.constants import DIIS_RELATIVE_LINDEP


def diis_coefficients(h):
    """The DIIS coefficients c of the bordered DIIS matrix h ((nd+1)^2, border
    in row and column 0), from its error block scaled to a largest diagonal
    of one; eigen-directions below DIIS_RELATIVE_LINDEP of the largest
    eigenvalue are dropped."""
    h = np.array(h)
    scale = np.max(np.diag(h)[1:].real)
    if scale > 0:
        h[1:, 1:] /= scale
    g = np.zeros(h.shape[0], h.dtype)
    g[0] = 1
    w, v = np.linalg.eigh(h)
    keep = abs(w) > DIIS_RELATIVE_LINDEP * abs(w).max()
    if keep.all():
        c = np.linalg.solve(h, g)
    else:
        c = np.dot(v[:, keep] / w[keep], np.dot(v[:, keep].T.conj(), g))
    return c[1:]


def scaled_extrapolate(diis, nd=None):
    """`lib.diis.DIIS.extrapolate` with the coefficients of
    `diis_coefficients`: the stored vectors summed in pyscf's blocks."""
    if nd is None:
        nd = diis.get_num_vec()
    if nd == 0:
        raise RuntimeError('No vector found in DIIS object.')
    xnew = None
    for i, ci in enumerate(diis_coefficients(diis._H[:nd + 1, :nd + 1])):
        xi = diis.get_vec(i)
        if xnew is None:
            xnew = np.zeros(xi.size, np.result_type(xi, ci))
        for p0, p1 in misc.prange(0, xi.size, lib_diis.BLOCK_SIZE):
            xnew[p0:p1] += xi[p0:p1] * ci
    return xnew


class ScaledCDIIS(scf_diis.CDIIS):
    """pyscf's CDIIS whose extrapolation is `scaled_extrapolate`."""

    def extrapolate(self, nd=None):
        return scaled_extrapolate(self, nd)


def install_scaled_diis(mf):
    """`mf.DIIS` set to `ScaledCDIIS` where pyscf's loop would build its
    CDIIS; what to put back (a list of (name, original) as
    `distributed_df._restore_methods` reads it). Nothing where the mean field
    asks for another DIIS (EDIIS, ADIIS, an object of its own, none) or
    already carries a `ScaledCDIIS`."""
    if mf.diis is not True or getattr(mf, 'DIIS', None) is not scf_diis.CDIIS:
        return []
    saved = [('DIIS', mf.__dict__.get('DIIS'))]
    mf.DIIS = ScaledCDIIS
    return saved
