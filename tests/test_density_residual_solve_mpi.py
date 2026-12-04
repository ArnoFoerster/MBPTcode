"""The orbital-density check's RI fit under real ranks.

    python tests/test_density_residual_solve_mpi.py                 # one rank
    OMP_NUM_THREADS=1 mpirun -n 2 python tests/test_density_residual_solve_mpi.py
    OMP_NUM_THREADS=1 mpirun -n 3 python tests/test_density_residual_solve_mpi.py

Script, not a pytest module: it initializes MPI, which the sandboxed test
runner cannot, and it exits with a status; every rank's verdict is gathered,
so a check that fails on rank 2 fails the run. tests/test_density_residual_solve.py
gates the same properties over simulated ranks.

Checks, water/cc-pVDZ Hartree-Fock, on the three-centre pass divided into
one block per auxiliary shell run of a small budget, so every rank takes
blocks:
  * one solve: the RI fit is solved on rank 0 alone, no other rank calls it
  * every rank returns the one-process residuals of the same inputs, bit for
    bit (each projection row is one rank's, the others add zeros)
  * a working set above max_memory raises MemoryError on every rank, and no
    rank solves
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__),
                                                '..')))

import numpy as np
import scipy.linalg
from pyscf import df, gto, scf

from src.Base.factorization import separable_ri
from src.Base.factorization.separable_ri import (orbital_density_residual,
                                                 residual_solve_bytes)
from src.Base.utils.parallel.mpi_grid import distributed, grid_comm
from tests.molecules import WATER

BASIS, AUXBASIS = 'cc-pvdz', 'cc-pvdz-ri'
#: A three-centre block budget of a few auxiliary functions, so that two and
#: three ranks each take several blocks of water's pass.
SMALL_BLOCK_BYTES = 8 * 24 * 24 * 6


def main(comm):
    rank = 0 if comm is None else comm.Get_rank()
    size = 1 if comm is None else comm.Get_size()
    verdicts = []

    def check(ok, label):
        verdicts.append((bool(ok), label))
        if rank == 0:
            print(f"  [{'ok' if ok else 'FAIL'}] {label}", flush=True)

    with distributed(None):
        mol = gto.M(atom=WATER, basis=BASIS, verbose=0)
        mf = scf.RHF(mol).density_fit(auxbasis=AUXBASIS)
        mf.conv_tol = 1e-10
        mf.kernel()
    auxmol = df.addons.make_auxmol(mol, AUXBASIS)
    orbitals = np.asarray(mf.mo_coeff, float)
    if comm is not None:
        orbitals = comm.bcast(orbitals, root=0)
    separable_ri.THREE_CENTER_BLOCK_BYTES = SMALL_BLOCK_BYTES
    rng = np.random.default_rng(7)
    fitted = rng.standard_normal((auxmol.nao_nr(), orbitals.shape[1]))
    if comm is not None:
        fitted = comm.bcast(fitted, root=0)

    calls, solve = [], scipy.linalg.solve

    def counted(*args, **kwargs):
        calls.append(1)
        return solve(*args, **kwargs)
    separable_ri.scipy.linalg.solve = counted

    serial = orbital_density_residual(mol, auxmol, orbitals, None, None,
                                      fitted=fitted, comm=None)
    del calls[:]
    if rank == 0:
        print(f'-- {size} rank(s)', flush=True)
    with distributed(comm):
        rel, absolute = orbital_density_residual(mol, auxmol, orbitals, None,
                                                 None, fitted=fitted,
                                                 comm=comm)
    solves = [len(calls)] if comm is None else comm.allgather(len(calls))
    check(solves == [1] + [0] * (size - 1),
          f'one solve, on rank 0 (solves per rank {solves})')
    check(np.array_equal(rel, serial[0])
          and np.array_equal(absolute, serial[1]),
          'every rank: the one-process residuals, bit for bit')

    del calls[:]
    small = mol.copy()
    need = residual_solve_bytes(auxmol.nao_nr(), orbitals.shape[1], True)
    small.max_memory = 0.5 * need / 1e6
    # caught inside the region: an exception that leaves it aborts every rank
    with distributed(comm):
        try:
            orbital_density_residual(small, auxmol, orbitals, None, None,
                                     fitted=fitted, comm=comm)
            refused = False
        except MemoryError as exc:
            refused = 'max_memory' in str(exc)
    check(refused, 'above max_memory: MemoryError on every rank')
    solves = [len(calls)] if comm is None else comm.allgather(len(calls))
    check(not any(solves), f'above max_memory: no rank solves ({solves})')

    every = [verdicts] if comm is None else comm.allgather(verdicts)
    failed = [(r, label) for r, own in enumerate(every)
              for ok, label in own if not ok]
    if rank == 0:
        for r, label in failed:
            print(f'  FAIL on rank {r}: {label}', flush=True)
        print('PASSED' if not failed else 'FAILED', flush=True)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main(grid_comm()[0]))
