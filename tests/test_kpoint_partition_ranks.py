"""The fragment partition of the periodic BSE over ranks: every rank gets rank
0's pairs, matrix and diabats, whatever its own input looks like.

    MBPT_USE_ELPA=0 OMP_NUM_THREADS=1 \\
        mpirun -n 2 python tests/test_kpoint_partition_ranks.py

Script and pytest module: under pytest every rank is a thread of one process
(`simulated_comm.run_simulated`), because MPI cannot initialize inside a
sandboxed test runner; run as a script under mpirun or srun it checks the same
over real ranks and exits non-zero if any check failed on any rank.

Ranks of one node with one BLAS may agree to the last bit, and the test would
pass by luck. So every rank but 0 gets an input of its own (`CASES`), each a
thing that two nodes do to one calculation, on a single k-point, where all
localized orbitals are picked from degenerate eigenspaces, and on a 1x1x3 mesh:

    overlap    noise of 1e-14 in the overlaps
    gauge      other orbitals inside each fragment, which the localization leaves
               open: the same spaces, so any rank alone gets the same diabats
    orbitals   other phases of the mean field's orbitals, integrals included,
               and the noise

Compared with rank 0's numbers on every rank: the matrix over the mean field's
orbitals, the working basis, A_PP, Sigma, its slope, A_eff and the couplings; with a serial run
A_eff; bit for bit what the ranks are handed (rotations, energies, matrix).
"""
import copy
import dataclasses
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf.pbc import gto as pbcgto
from pyscf.pbc import scf as pbcscf
from pyscf.pbc.lib.kpts_helper import conj_mapping
from scipy.linalg import block_diag

from src.Base.utils.parallel.mpi_grid import (distributed, grid_comm, lockstep,
                                              lockstep_mean_field)
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.fragments.kpoint_localization import KPointFragmentOrbitals
from src.fragments.kpoint_pairs import KPointPairs
from src.fragments.partition import FragmentPartition, working_basis
from src.SingleReference.Periodic.pbc_bse_operator import KPointBSE
from src.SingleReference.Periodic.pbc_integrals import PBCDFIntegrals

FRAGMENTS = [[0, 1], [2, 3]]
MESHES = (1, 3)
CASES = ('overlap', 'gauge', 'orbitals')
DIABATS = {0: 2, 1: 1}


def system(nk, comm=None):
    """(mean field, integrals, Omega_0, A_eff) of a serial run, from rank 0's
    mean field. Made before the ranks start: thread ranks share the mean field,
    and pyscf changes it while it evaluates the levels."""
    cell = pbcgto.M(a=np.diag([5.0, 5.0, 3.0]), unit='A',
                    atom='H 0 0 0.2; H 0.2 0 0.9; He 2.0 0.1 0; He 2.1 0 1.5',
                    basis='gth-dzvp', pseudo='gth-pade', precision=1e-9,
                    verbose=0)
    mf = pbcscf.KRHF(cell, cell.make_kpts([1, 1, nk])).density_fit()
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-7
    mf.kernel()
    assert mf.converged
    lockstep_mean_field(mf, comm)
    dfints = PBCDFIntegrals.from_scf(cell, mf)
    dfints.L = lockstep(dfints.L, comm)
    pairs = KPointPairs.from_mf(mf, FRAGMENTS, floor=0.5)
    operator = KPointBSE.from_integrals(dfints, pairs)
    omega = lockstep(float(np.linalg.eigvalsh(operator.dense)[0]) - 0.05, comm)
    return mf, dfints, omega, FragmentPartition.build(operator, pairs, DIABATS,
                                                      omega0=omega).a_eff


def noisy_overlaps(mf, rng):
    s = np.asarray(mf.get_ovlp())
    noise = 1e-14 * rng.standard_normal(s.shape)
    return s + noise + noise.transpose(0, 2, 1)


def with_other_phases(mf, dfints, rng):
    """(mean field, integrals) with another phase of every orbital."""
    phases = np.exp(2j * np.pi * rng.uniform(size=dfints.mo_energy.shape))
    own = copy.copy(mf)
    own.mo_coeff = [np.array(c) * p for c, p in zip(mf.mo_coeff, phases)]
    turned = [np.stack([block * phases[k].conj()[None, :, None]
                        * phases[to[k]][None, None, :]
                        for k, block in enumerate(blocks)])
              for blocks, to in zip(dfints.L, dfints.kconserv_pair)]
    return own, PBCDFIntegrals(turned, dfints.kconserv_pair, dfints.mo_energy,
                               dfints.mo_occ, dfints.kpts, cell=dfints.cell, mf=own)


def with_another_gauge(localized, rng):
    """The localized orbitals mixed inside each fragment."""
    def mixed(sp):
        turns = [np.linalg.qr(rng.standard_normal((n, n)))[0]
                 for n in (sp.n_a, len(sp.populations) - sp.n_a)]
        return dataclasses.replace(sp, rotation=sp.rotation @ block_diag(*turns))
    return dataclasses.replace(localized, spaces=tuple(
        tuple(mixed(sp) for sp in at_k) for at_k in localized.spaces))


def inputs(case, mf, dfints, rank):
    """(pairs, integrals) from what rank `rank` holds in this case."""
    rng = np.random.default_rng(rank)
    if case == 'orbitals' and rank:
        mf, dfints = with_other_phases(mf, dfints, rng)
    if case == 'gauge':
        localized = KPointFragmentOrbitals.from_mf(mf, FRAGMENTS, floor=0.5)
        if rank:
            localized = with_another_gauge(localized, rng)
        return KPointPairs.from_localized(localized, mf.get_ovlp(),
                                          conj_mapping(mf.cell, mf.kpts)), dfints
    if rank:
        mf, s = copy.copy(mf), noisy_overlaps(mf, rng)
        mf.get_ovlp = lambda *args: s
    return KPointPairs.from_mf(mf, FRAGMENTS, floor=0.5), dfints


def run_checks(comm, systems, case):
    """[(name, passed, detail)] of this rank; `systems`: nk -> system(nk)."""
    rank, out = (0 if comm is None else comm.Get_rank()), []

    def of_rank_0(x):
        return x if comm is None else comm.allgather(x)[0]

    def bits(name, arrays):
        mine = [np.asarray(a).tobytes() for a in arrays]
        out.append((name, mine == of_rank_0(mine), 'other bits than rank 0'))

    def numbers(name, x, want):
        off = float(np.abs(x - want).max())
        out.append((name, off < 1e-10, f'off by {off:.1e}'))

    for nk in MESHES:
        mf, dfints, omega, serial = systems[nk]
        pairs, own = inputs(case, mf, dfints, rank)
        operator = KPointBSE.from_integrals(own, pairs)
        part = FragmentPartition.build(operator, pairs, DIABATS, omega0=omega)
        t, at = pairs.amplitudes(np.eye(pairs.n_ov)), f'{case}, {nk} k-points: '
        upper = np.triu_indices(len(part.a_pp), 1)
        for name, x in dict(matrix=t @ operator.dense @ t.conj().T,
                            a_pp=part.a_pp, sigma=part.sigma, slope=part.dsigma,
                            a_eff=part.a_eff, couplings=part.a_eff[upper]).items():
            numbers(at + name, x, of_rank_0(x))
        off = float(np.abs(part.a_eff - serial).max())
        out.append((at + 'serial a_eff', off < 1e-8, f'off by {off:.1e}'))
        bits(at + 'rotations', (*pairs.mo_coeff, *pairs.u_occ, *pairs.u_vir))
        bits(at + 'energies and dense form', (operator.eps, operator.dense))
        basis = np.hstack([v.ravel() for v in working_basis(
            pairs, operator.eps).mo_vectors()])
        numbers(at + 'working basis', basis, of_rank_0(basis))
    return out


def refusal(comm, systems):
    """What a rank hears when rank 0's integrals belong to other orbitals."""
    mf, dfints = systems[3][:2]
    pairs = KPointPairs.from_mf(mf, FRAGMENTS, floor=0.5)
    other = with_other_phases(mf, dfints, np.random.default_rng(7))[1]
    try:
        KPointBSE.from_integrals(other, pairs)
    except (ValueError, RuntimeError) as error:
        return str(error)
    return 'not refused'


@pytest.fixture(scope='module')
def systems():
    return {nk: system(nk) for nk in MESHES}


@pytest.mark.parametrize('case, size', [(case, size) for case in CASES
                                        for size in (1, 2, 3)])
def test_every_rank_gets_the_diabats_of_rank_0(systems, case, size):
    failed = [f'rank {rank}: {name}: {detail}' for rank, checks in enumerate(
        run_simulated(run_checks, size, systems, case))
              for name, ok, detail in checks if not ok]
    assert not failed, '\n' + '\n'.join(failed)


@pytest.mark.parametrize('size', [1, 2])
def test_integrals_of_other_orbitals_are_refused_on_every_rank(systems, size):
    for heard in run_simulated(refusal, size, systems):
        assert 'different orbitals' in heard


def main(comm):
    root, count, failed = comm is None or comm.Get_rank() == 0, 0, 0

    def report(checks):
        every = comm.allgather(checks) if comm is not None else [checks]
        lines = [f'rank {rank}: {name}: {detail}'
                 for rank, rank_checks in enumerate(every)
                 for name, ok, detail in rank_checks if not ok]
        if root:        # at once: a rank that raises in the next case ends the job
            print(*lines, sep='\n', flush=True)
        return len(lines)

    with distributed(comm):
        if root:
            size = 1 if comm is None else comm.Get_size()
            print(f'k-point partition over {size} rank(s)', flush=True)
        systems = {nk: system(nk, comm) for nk in MESHES}
        for case in CASES:
            checks = run_checks(comm, systems, case)
            count, failed = count + len(checks), failed + report(checks)
        heard = refusal(comm, systems)
        failed += report([('other orbitals are refused',
                           'different orbitals' in heard, heard)])
    if root:
        print(f'{failed} FAILED' if failed else f'ALL PASSED ({count + 1} per rank)')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main(grid_comm()[0]))
