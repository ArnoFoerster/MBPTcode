"""The SCF in fixed point charges over real ranks.

    python tests/test_point_charges_mpi.py                 # one rank
    OMP_NUM_THREADS=1 mpirun -n 3 python tests/test_point_charges_mpi.py

Script, not a pytest module: it initializes MPI. tests/test_point_charges_over_ranks.py
gates the same over simulated ranks. Every rank's verdict is gathered.

Checks, water cc-pVDZ in three charges: the SCF in the charges over the ranks
went through the distributed driver, every rank holds rank 0's energy, spectrum
and density bit for bit, and they are the one-process SCF's within the
distributed SCF's bars.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np                                           # noqa: E402

from src.Base.utils.parallel.mpi_grid import distributed, grid_comm  # noqa: E402
from tests.test_distributed_fit_mpi import Gate              # noqa: E402
from tests.test_point_charges_over_ranks import (DM_FLOOR,  # noqa: E402
                                                  ENERGY_FLOOR, charged)


def main(comm):
    gate = Gate(comm)
    with distributed(None):
        serial = charged()
    with distributed(comm):
        mine = charged(comm)
    gate.check(mine['converged'], 'converged')
    if gate.size > 1:
        gate.check(mine['distributed'], 'through the distributed driver')
    every = gate.everyone((mine['e'], mine['eps'].tobytes(), mine['dm'].tobytes()))
    gate.check(all(x == every[0] for x in every),
               "every rank holds rank 0's energy, spectrum and density")
    de = abs(mine['e'] - serial['e'])
    dd = float(np.abs(mine['dm'] - serial['dm']).max())
    gate.check(de < ENERGY_FLOOR and dd < DM_FLOOR,
               "the one-process SCF's within the distributed SCF's bars",
               f'|dE| {de:.1e} Ha, |dD| {dd:.1e}')
    return gate.finish()


if __name__ == '__main__':
    sys.exit(main(grid_comm()[0]))
