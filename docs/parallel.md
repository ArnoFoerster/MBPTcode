# Threads, MPI and GPUs

## Threads

Set `OMP_NUM_THREADS` to the number of physical cores the run may use. It sets
the OpenMP and BLAS threads of PySCF and NumPy, and the thread pool of the
per-state quasiparticle root scan (`calc_qp_energy(n_workers=...)`). The pool
takes `n_workers`, else `OMP_NUM_THREADS`, else one thread per CPU the process
may run on, and never exceeds those CPUs; `n_workers=1` gives the serial scan.

Leave `OMP_PROC_BIND` unset. Pool threads inherit the main thread's CPU mask, so
a bound main thread confines the pool to its own CPUs, often a single core; the
scan then warns and shrinks the pool. With the pip wheels, export
`OMP_WAIT_POLICY=PASSIVE`: otherwise PySCF's OpenMP threads and NumPy's OpenBLAS
threads spin against each other on small calls.

Several processes on one machine each take `OMP_NUM_THREADS=T` and their own
T cores, bound by the launcher.

## Distributed eigensolve

The dense eigensolves of the Casida route (`CasidaSolver.solve`, behind the RPA,
GW and dense BSE routes) and of ADC (`solve_dense`) can run on
[ELPA](https://elpa.mpcdf.mpg.de/) over MPI ranks. They do so for a matrix of
dimension `numerics.layout.eigh_distribute_min` or more (5000 by default) whenever `mpi4py` and
ELPA's Python binding `pyelpa` both import, on one rank or on several.
Otherwise, or with `MBPT_USE_ELPA=0`, they call `scipy.linalg.eigh`, as they do
for every complex Hermitian matrix.

A visible GPU takes such a solve first. With the run's
`numerics.layout.eigh_device` at its default `auto` (or no `Numerics` passed to
`diagonalize_matrix` / `eigh_symmetric`), rank 0 solves a matrix of dimension
`eigh_distribute_min` or more on the GPU through CuPy when one is visible, and on the host when
the device runs out of memory or cuSOLVER refuses the size; `cpu` never uses the
GPU, `gpu` always does, at any size, and raises where it cannot. The served ranks
stay idle through a GPU solve.
`tests/test_eigh_device.py` pins the device solve to the host's.

`numerics.layout.device` (`cpu` by default, or `gpu`) puts array work on one GPU
per rank through `src/Base/utils/device.py`: the rank takes the GPU of its local
index among the node's ranks, `gpu` is refused where CuPy or a GPU is missing,
and a sum that feeds a result is fixed-order, so one device gives the same bits
at every rank count. The ADC(2) walk driver takes it as `--device`; the folded
operator's products then run on the GPU, in the call and in the force alike:
the whole column (singles, dressed factor, doubles, both back-transformations)
with the factors resident on the device and one copy back per product batch.
An operator whose factors and one tile's working set do not fit the GPU's free
memory is refused; more ranks, one GPU each, split the largest factor.
The rank counts are checked on simulated ranks only; MPI ranks sharing a GPU are
not yet checked, so a GPU walk runs on one rank.
The coupled-cluster codes (EE-CC3, CCSDT) take the same `device` setting and plan
the device's memory and the page-locked host memory of a run once
(`src/Base/utils/device_budget.py`); what does not fit the device stays on the
host (see [Coupled cluster](methods/coupled-cluster.md)).

## Memory of a job

pyscf's `max_memory` is 4000 MB unless it is set, whatever the machine holds,
and a density-fitting tensor above it is streamed from a scratch file at every
build. Inside a SLURM job `src/Base/utils/parallel/memory.py` reads what the
job was given and sets the run's budget from it, one reading for every part of
the code:

- `--mem` gives the memory of the node (`SLURM_MEM_PER_NODE`) and `--mem-per-cpu`
  that of one task; the node's figure is shared by the ranks on the node, so
  with eight ranks per node each rank plans for an eighth;
- `--mem=0` asks for the whole node: SLURM then leaves the figure out or sets it
  to 0, and the node's physical memory is read instead;
- only a fraction of the figure goes to `max_memory`, because the arrays pyscf
  does not count (orbital coefficients, factors, the interpreter) live beside
  them;
- outside SLURM nothing is read and pyscf's own default, or the value you set,
  stays. Photophysics runs take `--max-memory` or `PYSCF_MAX_MEMORY` there, and
  warn (`memory_budget_unknown`) when none is given.

Rank 0 runs the script alone; the other ranks wait to serve its eigensolves.
Open and close the script with

```python
import sys

from src.Base.utils.linear_algebra.diagonalization import (serve_distributed_solves,
                                                          release_workers)

if serve_distributed_solves():
    sys.exit(0)                     # a worker rank, released by rank 0 at the end

...                                 # the calculation, on rank 0 only

release_workers()
```

On one rank, or without `mpi4py` and `pyelpa`, both calls do nothing, so the
same script runs serially. Call
`serve_distributed_solves()` before anything imports `mpi4py`: `pyelpa` refuses
to load after it, and every solve then stays on `eigh`. A failure inside a
distributed solve, on any rank, aborts the job.

Rank 0 still builds and holds each matrix and its eigenvectors, and runs
everything outside the eigensolve on its own threads. ELPA spreads the
eigensolver's work and workspace over the ranks, not the matrices' memory.

A run whose ranks all work together (a mean field or a force divided over the
ranks) shares its own eigensolves the same way, without parking any rank: the
auxiliary metric's eigen-replacement in the density-fitted mean field, the
decomposition of the ISDF metric root (whose adjoint reads the same
eigensystem) and the mean field's generalized eigenproblem of every SCF cycle,
when the run asks for it. Every rank of the run's communicator solves such a
problem together through ELPA when `numerics.layout.shared_eigensolve_min` is
set, the dimension is that or more, and `pyelpa` imports on every rank;
otherwise rank 0, or for the SCF every rank, solves it with LAPACK as on one
rank. The field is a separate one from `eigh_distribute_min`, and its default
is None: off. With ELPA on, the DF metric's eigen-replacement moved the CzBN1
aug-cc-pVDZ ground state by 1e-5 Ha for a gain of 27 s on 4 nodes and 2 s on 8.
A run opts in on its own `Numerics`, the one object it hands down: the
mean field and its environment take it (`converged_factory(factory,
numerics)`, `environment.mean_field(mol, factory, numerics)`), and so does
every surface, chain and property route that converges an SCF, whoever built
the factory. The force's fitted metric factors (the Fock skeletons of the
mean-field force and of the orbital-response Lagrangian, the correlation
force's whitening) take it from the surface or chain that holds it; a call
with no run behind it (pyscf's own `mf.Gradients()`) solves them at the
defaults.
The eigenvectors of a shared solve take a fixed gauge (`eigenvector_gauge`: a
sign per vector, and a basis of each degenerate subspace taken from its
projector), so the two solvers hand the same vectors on up to rounding. ELPA's
results agree with LAPACK's to rounding, not to the bit, and change at rounding
with the number of ranks. Import `pyelpa` before `mpi4py` at the top of such a
script:

```python
import pyelpa                       # noqa: F401  (before mpi4py)
from mpi4py import MPI
```

`tests/test_elpa_eigh_mpi.py` checks these solves against the serial ones
under `mpirun`.

R ranks of T threads each:

```bash
export OMP_NUM_THREADS=T
export ELPA_DEFAULT_omp_threads=$OMP_NUM_THREADS
mpirun -n R --bind-to core --map-by slot:PE=T python run.py
```

ELPA's own OpenMP threads default to one per rank, and `OMP_NUM_THREADS` does
not reach them; `ELPA_DEFAULT_omp_threads` does, if `pyelpa` is linked against
the OpenMP build of ELPA (`libelpa_openmp`). Bind the ranks to cores: unbound
ranks run the solve far more slowly.

`pyelpa` is on neither PyPI nor conda-forge. Build it from `python/pyelpa` in
the source of the installed ELPA version: with ELPA's own
`./configure --enable-python`, or against the installed library with this
`setup.py` in `python/`, ELPA's `.pc` file on `PKG_CONFIG_PATH`, Cython
installed, `CC=mpicc`, and `pip install --no-build-isolation .`:

```python
import subprocess

import numpy
from Cython.Build import cythonize
from setuptools import Extension, setup


def pkg(flag):
    return subprocess.check_output(['pkg-config', flag, 'elpa_openmp'],
                                   text=True).split()


ext = Extension(
    'pyelpa.wrapper',
    sources=['pyelpa/wrapper.pyx'],
    include_dirs=[numpy.get_include()] + [f[2:] for f in pkg('--cflags-only-I')],
    extra_compile_args=[f for f in pkg('--cflags') if not f.startswith('-I')],
    extra_link_args=pkg('--libs'),
    define_macros=[('NPY_NO_DEPRECATED_API', 'NPY_1_7_API_VERSION')],
)

setup(name='pyelpa', version='2025.01.002',     # the ELPA release
      packages=['pyelpa'], ext_modules=cythonize([ext], language_level=3))
```

Write `elpa` for `elpa_openmp` where ELPA was built without OpenMP. To check
the setup, run `tests/test_elpa_casida.py` under `mpirun`: on more than one
rank it fails if a solve fell back to `eigh`.

## Running under MPI

The space-time GW routes, the ISDF fit, the BSE Davidson and the
density-fitted SCF divide their work over MPI ranks. Every rank runs the whole
script -- the SCF loop, the Davidson, the gradient, the geometry optimization --
and MPI lives only inside the numerical kernels: the time and frequency sweeps
of the GW self-energy, the ISDF fit, the BSE matrix-vector products, the SCF's
Coulomb, exchange and exchange-correlation builds, and the pieces of an
analytic force. A driver needs no communicator: the kernels read it from the
region the script opens once. (`solve_bse_isdf` also takes `comm=` and
`distribute=`, for a caller that wants a communicator other than the region's.)

```python
from pyscf import dft, gto

from src.Base.factorization.distributed_df import distributed_mean_field
from src.Base.numerics.numerics import Numerics
from src.Base.utils.parallel.mpi_grid import distributed, grid_comm
from src.SingleReference.BSE.solve import solve_bse_isdf

comm = grid_comm()[0]                  # COMM_WORLD, or None without mpi4py
with distributed(comm):
    mol = gto.M(atom='O 0 0 0.117; H 0 0.757 -0.469; H 0 -0.757 -0.469',
                basis='cc-pvdz')
    mf = dft.RKS(mol, xc='pbe0').density_fit(auxbasis='cc-pvdz-ri')
    distributed_mean_field(mf)         # J/K and the xc grid split over ranks
    numerics = Numerics(isdf={'level': 'G1'}, bse={'nroots': 5})
    omega, X, Y, info = solve_bse_isdf(mf, mol, mol.nelectron // 2,
                                       numerics=numerics)
    if comm is None or comm.Get_rank() == 0:
        print(omega)                   # the same bits on every rank
```

Launch it with `mpirun -n R python run.py`, with `OMP_NUM_THREADS` set to the
cores each rank may use (see [Threads](#threads)). Without `mpi4py`, or with
`MBPT_USE_MPI=0`, `grid_comm` returns None and the same script runs serially,
bit for bit the serial code.
`mpi4py` is imported on first use, never at module import.

### Numerical Hessians in a solvent

The displaced forces of a numerical Hessian in a `scheme-b` solvent are
independent of each other, so the ranks share them: each rank computes whole
forces, one displacement at a time, on a surface rebuilt from the record of
the reference geometry. This holds for both Hessians, the one with the slow
charges held and the one with them following. One rank needs the memory of a
serial force; for a large molecule start fewer ranks with more threads each.

### Analytic Hessians

An analytic Hessian divides its nuclear coordinates over the ranks: each rank
evaluates its own block of columns and all blocks are gathered
(`src/Base/utils/parallel/shared_columns.py`). Call it inside `distributed(comm)`
as above. More ranks than coordinates (3 per atom) bring nothing, and every rank
holds the factors whole, so the memory per rank is that of a one-rank run: use
few ranks per node with many threads each.

### Several nodes

Between nodes, MPI moves data by remote memory access, and the network card
must register (pin) a buffer's memory before it can use it. glibc gives every
array larger than 32 MB its own memory mapping and returns it to the system when
the array is freed, so an array allocated just before a transfer sits in memory
the card has never seen; registering it every time made a broadcast of 40 MB
arrays between two nodes 36 times slower than into one reused array. The
collectives of `src.Base.utils.parallel.mpi_grid` therefore move their data,
on a communicator that spans several nodes, through a buffer each thread keeps
for the whole run (`MPI_STAGE_DOUBLES`, 128 MiB). MPI calls made outside
`mpi_grid` (pyscf's, for one) do not go through it; for those, keep freed memory
in the process so it stays registered:

```bash
export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=1000000000000
srun -N 4 --ntasks-per-node 8 -c 16 python run.py
```

Inside one node the ranks share memory and none of this applies.

A solvent continuum works the same way. `SolventScreening.mean_field`
converges the solvated SCF through `distributed_mean_field`; the reaction
field of the cavity is cheap, so every rank computes it from the shared
density, and the code checks that it matches rank 0's. The gas-phase SCF
before it only supplies the starting density, so it is converged to the looser
`numerics.scf.prelude_tol` (`Numerics(scf={'prelude_tol': (1e-6, 1e-3)})`, the
default; `None` converges it fully): on a 71-atom emitter that cut the gas SCF
from 43 cycles to 9, for one more cycle in the continuum. The thresholds are
the run's, read off the `Numerics` the continuum is handed; they apply to a
mean field its builder marked as a prelude (`distributed_df.mark_prelude`, as
the production factory does), and a factory of your own converges fully
unless it marks its mean field the same way. A gradient chain in a
continuum also runs on sliced factors (`sliced=True`) and on the
row-distributed fit (`fit='rows'`): every interaction it reads (the dressed
one, the bare one the self-energy screens with, and the static one of a split
equilibrium) is built from the same fit as grid rows, so no rank holds a
factor whole.

Two ranks need not agree in the last bits of an orbital energy or a Davidson
residual, and a decision taken from such a number -- a grid size, when to stop
-- would then differ between them. So every kernel copies rank 0's version of
the inputs that can differ to all ranks on entry, and combines what it computes
so that its output is the same bits on every rank. Every decision a driver
takes is then the same on every rank, and the drivers stay in step without
talking to each other. `with distributed(comm, audit=True):` checks at run time
that the kernels saw identical inputs on every rank.

Two rules follow. A computation meant for one rank only, or a serial reference
inside the region, runs under `with distributed(None):`, since a kernel that
found the region's communicator would wait in a collective the other ranks
never enter. And an exception that leaves the region on any rank prints its
traceback and calls `comm.Abort(1)`, instead of leaving the other ranks waiting
until the wall clock ends the job.

The distributed eigensolve above is a different mode -- rank 0 runs the script
alone and the other ranks serve its eigensolves -- and returns the
eigenvectors on rank 0 only, so it does not combine with a distributed region:
in a script that opens one, set `MBPT_USE_ELPA=0`. `tests/test_mpi_routes.py`
under `mpirun` checks every distributed route against its serial reference;
`tests/README.md` lists the tests that gate each split.
