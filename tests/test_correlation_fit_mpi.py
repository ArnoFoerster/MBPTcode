"""The correlation fit and the MP2 ground state in a continuum over real ranks.

    python tests/test_correlation_fit_mpi.py                 # one rank
    OMP_NUM_THREADS=1 mpirun -n 2 python tests/test_correlation_fit_mpi.py
    OMP_NUM_THREADS=1 mpirun -n 4 python tests/test_correlation_fit_mpi.py

Script, not a pytest module: it initializes MPI. tests/test_correlation_fit_over_ranks.py
gates the same build over simulated ranks. Every rank's verdict is gathered.

Checks, water aug-cc-pVDZ (aug-cc-pVDZ-RI correlation fit, one frozen core):
  * the correlation fit (`correlation_df` over the ranks): every rank holds
    rank 0's tensor, row count and bits; also where each rank but rank 0
    reads its own spectrum as the other side of the cut (planted)
  * the MP2 ground state in toluene (IEF-PCM) on the tiled route over the
    ranks (`MP2State`, the energy and the relaxed density its force reads):
    it returns, every rank holds rank 0's numbers, and they are the serial
    dense route's within 1e-8; again with the planted split
"""
import hashlib
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np                                           # noqa: E402
from pyscf import gto                                        # noqa: E402

from src.Base.factorization import distributed_df            # noqa: E402
from src.Base.factorization.distributed_df import correlation_df  # noqa: E402
from src.Base.numerics.numerics import Numerics              # noqa: E402
from src.Base.utils.parallel.mpi_grid import distributed, grid_comm  # noqa: E402
from src.environments.reaction_field import ContinuumField   # noqa: E402
from src.environments.solvent_screening import SolventScreening  # noqa: E402
from src.gradients.state_models import HFState, MP2State     # noqa: E402
from tests.adc_common import ATOMS, make_scf_loop            # noqa: E402
from tests.test_distributed_fit_mpi import Gate              # noqa: E402

BASIS, AUX, NF = 'aug-cc-pvdz', 'aug-cc-pvdz-ri', 1
#: the tiled route against the serial dense one, energy (Ha) and density
ROUTE_TOL = 1e-8


def digest(a):
    a = np.ascontiguousarray(a)
    return a.shape, hashlib.blake2b(a.tobytes(), digest_size=16).hexdigest()


def plant_split(comm):
    """Each rank but rank 0 reads its spectrum as the other side of the cut,
    and its eigen-replacement keeps one row fewer."""
    rank = comm.Get_rank() if comm is not None else 0
    mode, decompose = distributed_df.metric_mode, distributed_df._eig_decompose

    def planted_mode(j2c):
        m = mode(j2c)
        return m if rank == 0 else ('cd' if m == 'eig' else 'eig')

    def planted_decompose(dev, j2c, lindep=distributed_df.LINEAR_DEP_THR):
        low = decompose(dev, j2c, lindep)
        return low if rank == 0 else low[1:]
    distributed_df.metric_mode = planted_mode
    distributed_df._eig_decompose = planted_decompose
    return mode, decompose


def mp2_in_toluene(mol, route, comm):
    field = ContinuumField.from_environment(SolventScreening(mol, solvent='toluene'))
    h, e = field.operator(np.zeros(field.nsites))
    model = MP2State(HFState(mol, make_scf_loop), NF, AUX, force_route=route,
                     numerics=Numerics())
    with distributed(comm):
        r = model(h, e)
    return r.energy, np.asarray(r.dm_eff)


def main(comm):
    gate = Gate(comm)
    mol = gto.M(atom=ATOMS, basis=BASIS, verbose=0)
    serial = mp2_in_toluene(mol, 'dense', None)
    for planted in (False, True):
        saved = plant_split(comm) if planted else None
        label = ' (ranks split at the cut, planted)' if planted else ''
        gate.section('the correlation fit' + label)
        with distributed(comm):
            t = np.concatenate(list(correlation_df(mol, AUX, mol.max_memory,
                                                   comm).loop()), axis=0)
        mine = digest(t)
        every = gate.everyone(mine)
        gate.check(all(d == every[0] for d in every),
                   "every rank holds rank 0's tensor, rows and bits",
                   f'{t.shape[0]} rows here')
        gate.section('MP2 ground state in toluene, tiled over the ranks' + label)
        e2, dm = mp2_in_toluene(mol, 'tiled', comm)
        every = gate.everyone((e2, digest(dm)))
        gate.check(all(x == every[0] for x in every),
                   "every rank holds rank 0's energy and relaxed density")
        de, dd = abs(e2 - serial[0]), float(np.max(np.abs(dm - serial[1])))
        gate.check(de < ROUTE_TOL and dd < ROUTE_TOL,
                   'the serial dense route within 1e-8',
                   f'|dE| {de:.1e} Ha, |dD| {dd:.1e}')
        if saved is not None:
            distributed_df.metric_mode, distributed_df._eig_decompose = saved
    return gate.finish()


if __name__ == '__main__':
    sys.exit(main(grid_comm()[0]))
