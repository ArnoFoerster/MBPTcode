"""The scaled CDIIS (`scaled_diis.ScaledCDIIS`) with the error vector divided
over the ranks of a distributed SCF.

Every rank of a distributed SCF runs pyscf's loop on replicated nao x nao
matrices, and the DIIS error vector is the largest piece of that loop's own
work: e = C^T (S D F - F D S) C, four nao^3 products a cycle, the same on every
rank. Its rows divide. With sdf = C^T S D F C (F, D and S symmetric),

    e[rows, :] = (sdf[:, rows])^T - sdf[rows, :]
    sdf[rows, :] = ((C[:, rows]^T S) D) F C
    sdf[:, rows] = C^T (S (D (F C[:, rows])))

eight products of rows x nao x nao. The rows are cut in fixed blocks of
`DIIS_ROW_BLOCK`, dealt round-robin over the ranks, so a block is the same
arithmetic at every rank count.

What a rank keeps: the blocks of each error vector it made, and every
extrapolated Fock matrix whole, as pyscf does. The DIIS matrix entries
<e_new, e_i> are the only sums over the error vector; each block's partial
dot products travel to every rank (one small allgather a cycle) and are added
in block order, so the entries, the coefficients and the extrapolated Fock
matrix are the same bits on every rank and at every rank count. The
extrapolation itself is `scaled_diis.scaled_extrapolate` (pyscf's on a scaled
DIIS matrix) on the whole Fock matrices, nothing communicated.

What the numbers do: a block's products are not the whole matrix's, so the
error vector differs from pyscf's in the last bits, and with it the DIIS
coefficients; the loop converges to the same tolerance along a trajectory
that differs at round-off. One rank (no communicator) is
`scaled_diis.ScaledCDIIS`, which `distributed_mean_field` installs there.

Only the case it divides is divided: a restricted Fock matrix (2-D F and D),
no orbital symmetry labels on C, no DIIS file. Anything else (UHF, ROHF,
symmetry, a `diis_file` restart) is pyscf's update on every rank, as before,
with the scaled extrapolation.
"""
import numpy as np
from pyscf import lib
from pyscf.scf import diis as scf_diis

from src.Base.numerics.constants import DIIS_ROW_BLOCK
from src.Base.pyscf.scaled_diis import ScaledCDIIS
from src.Base.utils.parallel.mpi_grid import lockstep


def row_blocks(n, block=None):
    """[(start, stop)] of the fixed row blocks of an n-row error matrix,
    `DIIS_ROW_BLOCK` rows each unless `block` says otherwise."""
    block = DIIS_ROW_BLOCK if block is None else block
    return [(p, min(p + block, n)) for p in range(0, n, block)]


def error_rows(s, d, f, C, start, stop):
    """Rows [start, stop) of the orthonormal-basis error matrix
    C^T (S D F - F D S) C, from the rows and the columns of sdf = C^T S D F C
    alone. Its diagonal is zero, as in pyscf's, where it is one element of sdf
    taken from itself; here the two come from different products."""
    Cr = C[:, start:stop]
    rows = lib.dot(lib.dot(lib.dot(lib.dot(Cr.T, s), d), f), C)
    cols = lib.dot(C.T, lib.dot(s, lib.dot(d, lib.dot(f, Cr))))
    err = cols.T - rows
    idx = np.arange(stop - start)
    err[idx, start + idx] = 0.0
    return err


class DistributedCDIIS(ScaledCDIIS):
    """`ScaledCDIIS` whose error vector is made and stored in row blocks per rank.

    Built by pyscf's loop as `mf.DIIS(mf, mf.diis_file)`, from the class
    `diis_class(comm)` binds to the communicator of the ranks running the loop.
    """

    #: The ranks the error vector is divided over (`diis_class`).
    comm = None

    def __init__(self, mf=None, filename=None, Corth=None):
        super().__init__(mf, filename, Corth)
        if self.comm is None:
            raise ValueError(
                'a DistributedCDIIS divides its error vector over ranks and '
                'needs their communicator: build it from diis_class(comm)')
        self._blocks = {}          # slot -> {block index: rows of e}
        self._locked = None
        self._divided = None

    def _divides(self, s, d, f):
        """Whether this SCF's update is the case divided here, decided once."""
        if self._divided is None:
            self._divided = (np.ndim(f) == 2 and np.ndim(d) == 2
                             and np.ndim(s) == 2 and self.Corth is not None
                             and getattr(self.Corth, 'orbsym', None) is None
                             and not isinstance(self.filename, str))
        return self._divided

    def update(self, s, d, f, *args, **kwargs):
        if not self._divides(s, d, f):
            return super().update(s, d, f, *args, **kwargs)
        if self._locked is not self.Corth:
            # the error rows of every rank must be rows of ONE basis
            self.Corth = self._locked = lockstep(np.asarray(self.Corth),
                                                 self.comm, check=True)
        f_prev = kwargs.get('f_prev', None)
        x = f if abs(self.damp) < 1e-6 or f_prev is None else (
            f * (1 - self.damp) + f_prev * self.damp)
        xnew = self._update(s, d, f, x)
        if self.rollback > 0 and len(self._bookkeep) == self.space:
            self._bookkeep = self._bookkeep[-self.rollback:]
        return xnew

    def _update(self, s, d, f, x):
        """`lib.diis.DIIS.update(x, xerr)` with the error vector in blocks:
        the same bookkeeping, slots and DIIS matrix layout as pyscf's."""
        rank, size = self.comm.Get_rank(), self.comm.Get_size()
        C = self.Corth
        blocks = row_blocks(C.shape[1])
        mine = range(rank, len(blocks), size)
        # push_err_vec
        self._err_vec_touched = True
        if self._head >= self.space:
            self._head = 0
        self._blocks[self._head] = {
            b: error_rows(s, d, f, C, *blocks[b]) for b in mine}
        self.push_vec(x)
        nd = self.get_num_vec()
        if nd < self.min_space:
            return x
        new = self._blocks[self._head - 1]
        partial = [(b, [float(np.vdot(new[b], self._blocks[i][b]))
                        for i in range(nd)]) for b in mine]
        sums = np.zeros(nd)
        for b, dots in sorted(pair for part in self.comm.allgather(partial)
                              for pair in part):
            sums += dots
        if self._H is None:
            self._H = np.zeros((self.space + 1, self.space + 1))
            self._H[0, 1:] = self._H[1:, 0] = 1
        self._H[self._head, 1:nd + 1] = sums
        self._H[1:nd + 1, self._head] = sums
        return self.extrapolate(nd).reshape(x.shape)

    def get_err_vec(self, idx):
        if not self._divided:
            return super().get_err_vec(idx)      # pyscf's update, undivided
        raise NotImplementedError(
            'a distributed DIIS holds only its own row blocks of each error '
            'vector; the DIIS matrix entries are its sums')


def diis_class(comm):
    """`DistributedCDIIS` bound to `comm`: a class, because pyscf's loop
    builds its DIIS from `mf.DIIS(mf, mf.diis_file)` and checks it is one."""
    return type('DistributedCDIIS', (DistributedCDIIS,), {'comm': comm})


def install_distributed_diis(mf, comm):
    """`mf.DIIS` set to `DistributedCDIIS` over `comm` where pyscf's loop
    would build its CDIIS; what to put back (`distributed_df._restore_methods`).
    Nothing where the mean field asks for another DIIS (EDIIS, ADIIS, an object
    of its own, none) or keeps a DIIS file."""
    if (mf.diis is not True
            or getattr(mf, 'DIIS', None) not in (scf_diis.CDIIS, ScaledCDIIS)
            or isinstance(getattr(mf, 'diis_file', None), str)):
        return []
    saved = [('DIIS', mf.__dict__.get('DIIS'))]
    mf.DIIS = diis_class(comm)
    return saved
