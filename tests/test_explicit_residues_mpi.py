"""The explicit residue route's pair columns of C_ov over real ranks.

    python tests/test_explicit_residues_mpi.py                 # one rank
    OMP_NUM_THREADS=1 srun --mpi=pmi2 -n 3 python tests/test_explicit_residues_mpi.py

Script, not a pytest module: it initializes MPI. The real-rank twin of
`test_explicit_residues_over_ranks.py`: rank 0 builds water/cc-pVDZ's explicit
quasiparticle set (`test_qp_solve_memory`'s system) and hands it to every
rank; each rank then solves it with C_ov held by its pair columns
(`qp_space_time.ColumnRealScreening`), and its roots, eps_bar, X_bar and D_bar are
checked against rank 0's single-rank solve within the summation order. Every
rank's verdict is gathered.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np                                           # noqa: E402
from pyscf import gto                                        # noqa: E402

import src.gradients.gwbse.qp_space_time as qp_space_time    # noqa: E402
from src.Base.numerics.numerics import Numerics              # noqa: E402
from src.Base.utils.parallel.mpi_grid import grid_comm       # noqa: E402
from src.gradients.gwbse.excited_state import ExcitedStateChain  # noqa: E402
from tests.isdf_test_grid import g1_numerics                 # noqa: E402
from tests.test_distributed_fit_mpi import Gate              # noqa: E402
from tests.test_qp_solve_memory import BASIS, MOLS, scf_factory  # noqa: E402

#: |rank - serial| allowed (`test_explicit_residues_over_ranks`)
OVER_RANKS_TOL = 1e-10


def water_system():
    """`test_qp_solve_memory`'s explicit set on water, on one process."""
    mol = gto.M(atom=MOLS['water'], basis=BASIS, verbose=0)
    mf = scf_factory(mol)
    nocc = mol.nelectron // 2
    ch = ExcitedStateChain(
        mol, scf_factory, mf=mf, numerics=g1_numerics(mol, Numerics(
            bse={'solver': 'davidson', 'nroots': 5},
            qp={'window': tuple(range(nocc - 2, nocc + 2))})))
    x_mo, d, eps = ch.factors_at(mol, mf)[:3]
    return dict(x_mo=np.asarray(x_mo), d=np.asarray(d), eps=eps, nocc=nocc,
                states=np.union1d(ch.resolved.qp_set, [nocc - 3]),
                grid=ch.conventions.gw_grid, nu=ch.conventions.nu,
                wt=ch.conventions.wt, mu=0.5 * (eps[nocc - 1] + eps[nocc]))


def solve(s, comm):
    ro = {}
    out = qp_space_time.qp_set_gradient(
        s['x_mo'], s['d'], s['eps'], s['nocc'], s['grid'], s['nu'], s['wt'],
        s['states'], np.linspace(0.4, 1.3, len(s['states'])), mu=s['mu'],
        residue_route='explicit', route_out=ro, comm=comm)
    return [np.array(a) for a in out], ro['routes']


def main(comm):
    gate = Gate(comm)
    gate.section('explicit residues by pair columns')
    system = water_system() if gate.rank == 0 else None
    serial = solve(system, None) if gate.rank == 0 else None
    if comm is not None:
        system, serial = comm.bcast((system, serial), root=0)
    got, routes = solve(system, comm)
    gate.check('explicit' in routes.values(), 'the set takes explicit residues')
    gate.check(routes == serial[1], 'the routes are the single rank\'s')
    for a, b, name in zip(got, serial[0], ('roots', 'eps_bar', 'X_bar',
                                           'D_bar')):
        err = float(np.abs(a - b).max())
        gate.check(err < OVER_RANKS_TOL,
                   f'{name} is the single rank\'s within {OVER_RANKS_TOL:g}',
                   f'max |diff| {err:.2e}')
    return gate.finish()


if __name__ == '__main__':
    sys.exit(main(grid_comm()[0]))
