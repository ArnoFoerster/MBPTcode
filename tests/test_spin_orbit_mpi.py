"""The two-electron spin-orbit mean-field term under real ranks.

    python tests/test_spin_orbit_mpi.py                          # one rank
    OMP_NUM_THREADS=1 mpirun -n 2 python tests/test_spin_orbit_mpi.py
    OMP_NUM_THREADS=1 mpirun -n 3 python tests/test_spin_orbit_mpi.py

Script, not a pytest module: it initializes MPI, which the sandboxed test
runner cannot, and it exits with a status. `main(comm)` takes the
communicator, so `run_simulated(main, n)` runs the same checks over
thread-ranks (tests/test_spin_orbit_ranks.py does). Every rank's verdict is
gathered.

Checks, on formaldehyde (cc-pVDZ, RHF), for SOMF and for AMFI, with every
rank but 0 handed its own density (rank 0's plus 1e-9 r, the way two nodes'
SCFs differ in their last bits, here far beyond them):
  * the integral pass ran on rank 0 and on no other rank (one build for SOMF,
    one per atom for AMFI);
  * every rank holds rank 0's spin-orbit operator, bit for bit, and that is
    the serial operator of rank 0's density, bit for bit;
  * the operator in the orbital basis (`soc_operator_mo`) is the serial one
    on every rank, bit for bit, on rank 0's mean field (`lockstep_mean_field`,
    as a chain's kernels hold it; the transform reads each rank's orbitals);
  * 'ri-somf', which divides its tiles over the ranks, cut into several tiles
    a rank: every rank holds the serial operator of rank 0's density, bit for
    bit;
  * the step the X2C operator runs in (`on_root_with_node_cpus`): rank 0
    alone runs it and gets its value, the other ranks get None, rank 0 runs
    on at least its own CPUs meanwhile, with its memory interleaved over
    every memory node it may use under real ranks where the kernel has
    policies and there is more than one, and every rank has its own CPU mask
    and memory policy back after it;
  * the operator's nuclear derivative at a fixed density, Richardson over
    both terms ('x2c' with 'ri-somf', `richardson_operator_derivative`, the
    one GW-BSE and ADC(2) take), with every rank but 0 handed its own
    density and weights as above: every rank holds the serial derivative of rank 0's,
    bit for bit, and the X2C builds are divided over the ranks (every rank
    builds some, each displacement once); and at every displaced geometry
    of the Richardson difference, the 'ri-somf' term one rank builds alone
    holds the bits of the one all ranks build together, cut into several
    tiles a rank, and so does the X2C term.
"""
import os
import sys
import threading

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__),
                                                '..')))

import numpy as np
from pyscf import gto, scf

from src.Base.numerics.numerics import Numerics
from src.Base.utils.parallel.mpi_grid import (distributed, grid_comm,
                                             lockstep_mean_field,
                                             on_root_with_node_cpus)
from src.Base.pyscf import spin_orbit_mean_field, x2c_spin_orbit
from src.Base.pyscf.spin_orbit_mean_field import _soc_jk_ri
from src.Base.utils.parallel import mpi_grid, threads
from src.Base.geometry.geometry import molecule_at
from src.properties.spin_orbit import (declared_operator,
                                       richardson_operator_derivative,
                                       soc_operator, soc_operator_mo,
                                       x2c_one_electron)
from tests.test_distributed_fit_mpi import Gate, bitwise, serial

CH2O = ('C 0 0 -0.5296; O 0 0 0.6771; H 0 0.9343 -1.1163; '
        'H 0 -0.9343 -1.1163')

#: How far every rank r > 0 moves its density off rank 0's: 1e-9 r.
DENSITY_SKEW = 1e-9

#: The fitting basis of the 'ri-somf' check, and tiles of 1e-4 GB, which cut
#: formaldehyde into several tiles a rank.
RI_AUXBASIS = 'cc-pvdz-jkfit'
RI_TILES = Numerics().derive('several tiles a rank on a small molecule',
                             layout={'tile_gb': 1e-4})


def formaldehyde():
    """(mol, mf) at a converged RHF, serially on every rank."""
    mol = gto.M(atom=CH2O, basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-10
    with distributed(None):
        mf.kernel()
    return mol, mf


#: The operator derivative's run: the 'ri-somf' fit in RI_AUXBASIS.
DERIVATIVE_NUMERICS = Numerics().derive(
    'the spin-orbit operator derivative of the rank check',
    properties={'soc_auxbasis': RI_AUXBASIS})

#: The integral pass and the X2C build, and this rank's count of their calls
#: (thread-local, so that thread-ranks count their own).
_REAL_JK = spin_orbit_mean_field._soc_jk
_REAL_X2C = x2c_spin_orbit._x2c_build
_BUILDS = threading.local()
_X2C = threading.local()


def _counted_x2c(mol):
    if getattr(_X2C, 'on', False):
        _X2C.n += 1
    return _REAL_X2C(mol)


def x2c_builds_of(fn, *args, **kwargs):
    """(fn(*args, **kwargs), the X2C builds it ran on this rank)."""
    _X2C.on, _X2C.n = True, 0
    try:
        return fn(*args, **kwargs), _X2C.n
    finally:
        _X2C.on = False


def _counted_jk(mol, dm):
    if getattr(_BUILDS, 'on', False):
        _BUILDS.n += 1
    return _REAL_JK(mol, dm)


def builds_of(fn, *args, **kwargs):
    """(fn(*args, **kwargs), the integral passes it ran on this rank)."""
    _BUILDS.on, _BUILDS.n = True, 0
    try:
        return fn(*args, **kwargs), _BUILDS.n
    finally:
        _BUILDS.on = False


def main(comm):
    """Every check on this rank of `comm` (None serially); 0 when every rank
    passed."""
    gate = Gate(comm)
    # installed by every rank, the same function each time: no rank undoes
    # another's
    spin_orbit_mean_field._soc_jk = _counted_jk
    x2c_spin_orbit._x2c_build = _counted_x2c
    with distributed(comm):
        mol, mf = formaldehyde()
        # rank 0's mean field on every rank, as the kernels of a chain make it
        lockstep_mean_field(mf)
        dm = mf.make_rdm1()
        mine = dm + DENSITY_SKEW * gate.rank
        for two_electron in ('somf', 'amfi'):
            gate.section(f'two_electron={two_electron!r}')
            term = {'two_electron': two_electron, 'one_electron': 'x2c'}
            reference = serial(soc_operator, mol, dm, **term)
            h, builds = builds_of(soc_operator, mol, mine, **term)
            want = (mol.natm if two_electron == 'amfi' else 1) \
                if gate.rank == 0 else 0
            per_rank = gate.everyone(builds)
            gate.check(builds == want, 'integral pass on rank 0 only',
                       f'builds per rank {per_rank}')
            gate.check(bitwise((h,), (gate.everyone(h)[0],)),
                       "rank 0's operator on this rank")
            gate.check(bitwise((h,), (reference,)),
                       "the serial operator of rank 0's density",
                       f'{abs(h - reference).max():.1e}')
            mo = soc_operator_mo(mf, mol, **term)
            mo_reference = serial(soc_operator_mo, mf, mol, **term)
            gate.check(bitwise((mo,), (mo_reference,)),
                       'the serial operator in the orbital basis')
        gate.section("two_electron='ri-somf'")
        reference = serial(_soc_jk_ri, mol, dm, RI_AUXBASIS, None, RI_TILES)
        h = _soc_jk_ri(mol, mine, RI_AUXBASIS, comm, RI_TILES)
        gate.check(bitwise((h,), (reference,)),
                   "the serial operator of rank 0's density",
                   f'{abs(h - reference).max():.1e}')
        gate.section('one rank, on the CPUs of its node')
        own, policy = _mask(), threads.memory_policy()
        nodes = threads._allowed_memory_nodes()
        out = on_root_with_node_cpus(
            lambda: (gate.rank, _mask(), threads.memory_policy()), comm)
        if gate.rank == 0:
            gate.check(out is not None and out[0] == 0, 'rank 0 runs the step')
            gate.check(own is None or own <= out[1],
                       'on at least its own CPUs',
                       f'{len(own or ())} own, {len(out[1] or ())} during')
            dealt = (threads._MPOL_INTERLEAVE, frozenset(nodes))
            gate.check(policy is None or len(nodes) < 2
                       or not mpi_grid._genuine_mpi(comm) or out[2] == dealt,
                       'its memory interleaved over every node',
                       f'{len(nodes)} nodes, policy {out[2]}')
        else:
            gate.check(out is None, 'the other ranks get None')
        gate.check(_mask() == own, 'every rank has its own CPU mask back')
        gate.check(threads.memory_policy() == policy,
                   'every rank has its own memory policy back')
        derivatives(gate, mol, dm, mine)
    return gate.finish()


def derivatives(gate, mol, dm, mine):
    """The operator derivative checks of `main` (module docstring)."""
    weights = np.random.default_rng(7).standard_normal((2,) + dm.shape)
    skewed = weights + DENSITY_SKEW * gate.rank
    natm3 = 3 * mol.natm
    gate.section('the Richardson operator derivative over the ranks')
    term = declared_operator(DERIVATIVE_NUMERICS)
    (reference, _), _ = x2c_builds_of(
        serial, richardson_operator_derivative, mol, dm, weights, term,
        DERIVATIVE_NUMERICS)
    (out, record), builds = x2c_builds_of(
        richardson_operator_derivative, mol, mine, skewed, term,
        DERIVATIVE_NUMERICS)
    for part in ('one_electron', 'two_electron'):
        gate.check(bitwise((out[part],), (reference[part],)),
                   f"the serial {part} derivative of rank 0's density",
                   f'{abs(out[part] - reference[part]).max():.1e}')
    per_rank = gate.everyone(builds)
    # the X2C term at two steps, two signs: 4 builds a coordinate
    gate.check(sum(per_rank) == 4 * natm3 and min(per_rank) > 0,
               'each X2C build once, on every rank',
               f'builds per rank {per_rank}')
    gate.section('a displaced build by one rank alone and by all ranks')
    h = DERIVATIVE_NUMERICS.properties.soc_operator_step
    h_x2c = DERIVATIVE_NUMERICS.properties.soc_operator_step_x2c
    coords = mol.atom_coords()
    ri_same, x2c_same, worst = True, True, 0.0
    for k in range(natm3):
        for step in (h, -h, 2 * h, -2 * h):
            c = coords.copy()
            c[divmod(k, 3)] += step
            at = molecule_at(mol, c)
            together = _soc_jk_ri(at, mine, RI_AUXBASIS, gate.comm, RI_TILES)
            alone = serial(_soc_jk_ri, at, dm, RI_AUXBASIS, None, RI_TILES)
            ri_same &= bitwise((together,), (alone,))
            worst = max(worst, abs(together - alone).max())
        for step in (h_x2c, -2 * h_x2c):
            c = coords.copy()
            c[divmod(k, 3)] += step
            at = molecule_at(mol, c)
            x2c_same &= bitwise((x2c_one_electron(at),),
                                (serial(x2c_one_electron, at),))
    gate.check(ri_same, "'ri-somf' alone = together at every displacement",
               f'{worst:.1e}')
    gate.check(x2c_same, 'X2C alone = together at every coordinate')


def _mask():
    """This thread's CPU mask, None where the OS has none."""
    return os.sched_getaffinity(0) if hasattr(os, 'sched_getaffinity') else None


if __name__ == '__main__':
    sys.exit(main(grid_comm()[0]))
