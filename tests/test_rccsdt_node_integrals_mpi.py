"""The device RCCSDT's integrals and RestrictedHamiltonian held once per node, over real ranks.

    python tests/test_rccsdt_node_integrals_mpi.py                 # one rank
    OMP_NUM_THREADS=1 mpirun -n 4 python tests/test_rccsdt_node_integrals_mpi.py

Script, not a pytest module: it initializes MPI. `ground.device._node_integrals` on a genuine communicator: the
node's first rank runs pyscf's ao2mo and writes <pq|rs> and <pq||rs> into node-shared memory; every rank's eris
(Fock matrix, orbital energies, <pq|rs>) and RestrictedHamiltonian (f, g_aaaa, g_abab) equal, bitwise, the ones
the same rank builds alone (no communicator); the shared arrays are one window per node (the node's other ranks
allocate nothing). Every rank's verdict is gathered.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np                                           # noqa: E402
from pyscf import gto, scf                                   # noqa: E402
from pyscf.cc import rccsdt                                  # noqa: E402

from src.Base.utils.parallel import mpi_grid                 # noqa: E402
from src.Base.utils.parallel.mpi_grid import grid_comm       # noqa: E402
from src.SingleReference.CC.ccsdt.ground import device as rd  # noqa: E402
from tests.test_distributed_fit_mpi import Gate              # noqa: E402

ATOM = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'


def main(comm):
    gate = Gate(comm)
    gate.section('node-shared integrals of the device RCCSDT')
    mf = scf.RHF(gto.M(atom=ATOM, basis='6-31g', verbose=0)).run(conv_tol=1e-12)
    mycc = rccsdt.RCCSDT(mf, frozen=1)
    eris0, ham0 = rd._node_integrals(mycc, None)
    gate.check(ham0.g_abab is eris0.pppp, 'alone: <pq|rs> is pyscf\'s eris.pppp itself (no copy)')
    if comm is None or comm.Get_size() == 1:
        gate.say('one rank: no shared windows to build')
        return gate.finish()
    eris, ham = rd._node_integrals(mycc, comm)
    pairs = [('eris.fock', eris.fock, eris0.fock), ('eris.mo_energy', eris.mo_energy, eris0.mo_energy),
             ('eris.pppp', eris.pppp, eris0.pppp), ('ham.f', ham.f, ham0.f), ('ham.g_aaaa', ham.g_aaaa, ham0.g_aaaa),
             ('ham.g_abab', ham.g_abab, ham0.g_abab)]
    for label, a, b in pairs:
        a, b = np.asarray(a), np.asarray(b)
        gate.check(a.shape == b.shape and np.array_equal(a, b), f'{label} = this rank alone, bitwise')
    gate.check(ham.g_abab is eris.pppp and ham.no == ham0.no, 'one <pq|rs> array serves eris and the Hamiltonian')
    node = mpi_grid._node_of(comm)
    gate.check(len(node.windows) >= 2, 'the two arrays are shared windows on the node', f'{len(node.windows)} held')
    owns = [bool(np.asarray(ham.g_abab).flags.owndata), bool(np.asarray(ham.g_aaaa).flags.owndata)]
    gate.check(not any(owns), 'no rank holds a private copy of <pq|rs> or <pq||rs>', f'owndata {owns}')
    gate.info(f'{comm.Get_size()} ranks on {len(set(gate.everyone(os.uname().nodename)))} node(s), '
              f'nmo {ham.f.shape[0]}')
    return gate.finish()


if __name__ == '__main__':
    sys.exit(main(grid_comm()[0]))
