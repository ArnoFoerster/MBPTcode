"""Active-space CCSDT on an MPI communicator (Distributed-CC) against the shared-memory pyscf solver.

Frozen-core water/cc-pVDZ as an (8 electrons, 23 orbitals) active space; every rank runs the distributed RCCSDT and
rank 0 compares its energy with pyscf's own RCCSDT. Needs mpi4py and Distributed-CC (github.com/jinyuchem/
Distributed-CC) in the environment.

    srun --mpi=pmix python tools/active_space/check_distributed_ccsdt.py
"""
import os
import sys

from pyscf import ao2mo, gto, mcscf, scf

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))

from src.EffectiveHamiltonian.solvers.backends import CoupledClusterSolver  # noqa: E402

# the two solvers run the same equations; they differ by the order of the parallel sums only
ENERGY_AGREEMENT_HA = 1e-8


def main():
    # importing mpi4py runs MPI_Init, so the layer sweep that imports every tool must not reach it
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    mol = gto.M(atom='O 0 0 0.117; H 0 0.757 -0.468; H 0 -0.757 -0.468', basis='ccpvdz', verbose=0)
    # one SCF on rank 0, broadcast: ranks that each ran their own can differ in orbital signs
    payload = None
    if rank == 0:
        mf = scf.RHF(mol).run(conv_tol=1e-12)
        casci = mcscf.CASCI(mf, mol.nao - 1, 8)
        h1, ecore = casci.get_h1eff()
        eri = ao2mo.restore(1, casci.get_h2eff(), casci.ncas)
        payload = (h1, eri, ecore, casci.ncas)
    h1, eri, ecore, ncas = comm.bcast(payload, root=0)
    args = (h1, eri, ncas, 8)
    e_mpi = CoupledClusterSolver(order=3, comm=comm).roots(*args)[0][0]
    if rank == 0:
        e_ref = CoupledClusterSolver(order=3).roots(*args)[0][0]
        print(f'ranks {comm.Get_size()}  E_act MPI {e_mpi:.12f}  shared {e_ref:.12f}  '
              f'diff {e_mpi - e_ref:.3e}  E_tot {e_mpi + ecore:.12f}')
        assert abs(e_mpi - e_ref) < ENERGY_AGREEMENT_HA

if __name__ == '__main__':
    main()
