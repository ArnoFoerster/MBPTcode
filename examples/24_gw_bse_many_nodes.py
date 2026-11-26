"""S1, T1 and Delta-E_ST by BSE@G0W0 for a large molecule, spread over many nodes

The production route for a few hundred atoms, made of five library calls on a
plain pyscf Kohn-Sham object:

    1. `isdf_jk`: the range-separated hybrid's exchange (LRC-wPBEh) from ISDF,
    2. `distributed_mean_field`: the SCF, its Fock build divided over the ranks,
    3. `separable_factors`: the ISDF factors of the GW and the BSE, which REUSE
       the SCF's own fit (the fit is the expensive part: built once),
    4. `solve_bse_isdf(qp='G0W0')`: G0W0 on every orbital (space-time
       self-energy, Pade continuation) and the singlet BSE (Tamm-Dancoff,
       static W) in ONE call,
    5. `solve_bse_isdf(spin='triplet')`: the triplet on the same
       quasiparticle energies and the same W(0), no second GW.

The ranks never appear in the calls. `distributed(comm)` makes the
communicator current, and every kernel inside the block splits its own work
over it: the SCF, the fit (by rows), the self-energy and the Davidson.

On one machine this runs as it is, on formaldehyde:

    python examples/24_gw_bse_many_nodes.py

On a cluster, one rank per 16-core NUMA domain and 16 threads per rank; on
four 128-core nodes that is 32 ranks:

    export OMP_WAIT_POLICY=passive PYSCF_TMPDIR=<node-local scratch>
    export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=1000000000000
    srun --mpi=pmix -N 4 -n 32 --ntasks-per-node 8 -c 16 \\
        python -u examples/24_gw_bse_many_nodes.py

The two MALLOC variables keep large arrays on the heap, so the network
reuses the memory it registered on the first transfer instead of registering
every new buffer again. For your own molecule replace `mol` (pyscf reads an
xyz file: `gto.M(atom='molecule.xyz', ...)`) and set NROOTS; MAX_MEMORY_MB is
per rank, here for nodes of about 1 TB.

A few virtual orbitals tens of eV up warn QPWeightOutside (a pole strength
just above 1, kept); they do not reach the lowest excitations.
"""
import os
import sys

# Threads per rank, set BEFORE numpy loads: BLAS reads them once.
THREADS = 16
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = str(THREADS)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from pyscf import dft, gto  # noqa: E402

from src.Base.basis.ri_fallback import paired_auxbasis  # noqa: E402
from src.Base.factorization.df_distribution import distributed_handles  # noqa: E402
from src.Base.factorization.distributed_df import distributed_mean_field  # noqa: E402
from src.Base.factorization.isdf_jk import isdf_jk  # noqa: E402
from src.Base.factorization.separable_ri import resolve_isdf_grid  # noqa: E402
from src.Base.geometry.geometry import elements_of  # noqa: E402
from src.Base.numerics.constants import HARTREE_TO_EV, SEPARABLE_AUX_GAUGE  # noqa: E402
from src.Base.numerics.numerics import Numerics  # noqa: E402
from src.Base.utils.parallel.mpi_grid import distributed, grid_comm  # noqa: E402
from src.SingleReference.BSE.solve import solve_bse_isdf  # noqa: E402
from src.SingleReference.GW.space_time import separable_factors  # noqa: E402

GRID = 'G3'               # ISDF grid level: G3 keeps the lowest BSE roots within 2 meV
PIVOTS_PER_ATOM = 250     # points of the AO-product fit; 500 per atom for aug-cc-pVTZ
NROOTS = 3
MAX_MEMORY_MB = 100000    # per rank

mol = gto.M(atom='''C  0.000  0.000 -0.529
                    O  0.000  0.000  0.677
                    H  0.000  0.935 -1.114
                    H  0.000 -0.935 -1.114''',
            basis='aug-cc-pvdz', max_memory=MAX_MEMORY_MB, verbose=0)
nocc = mol.nelectron // 2
pivots = PIVOTS_PER_ATOM * mol.natm
auxbasis = paired_auxbasis(mol.basis)   # the -ri set of the basis

# Every numerical choice in one object, handed to every call. The SCF's
# exchange and the GW/BSE factors use the same fit, which is what lets
# step 3 reuse it.
numerics = Numerics(
    isdf={'level': GRID, 'fit': 'rows', 'test_set': 'ao_products',
          'pivot_points': pivots},
    layout={'sliced': True},
    scf={'route': 'isdf', 'grid_level': GRID, 'test_set': 'ao_products',
         'pivot_points': pivots, 'xc_grid': 4,
         'conv_tol': 1e-10, 'conv_tol_grad': 1e-7},
    bse={'nroots': NROOTS})

# 1. Kohn-Sham with ISDF exchange (built here, converged below)
counts, n_start = resolve_isdf_grid(GRID, mol.basis, elements_of(mol),
                                    auxbasis=auxbasis)
mf = dft.RKS(mol, xc='lrc-wpbeh')
mf.grids.level, mf.conv_tol, mf.conv_tol_grad = 4, 1e-10, 1e-7
mf = isdf_jk(mf, auxbasis=auxbasis, counts=counts, n_start=n_start,
             numerics=numerics)

world, rank, size = grid_comm()
with distributed(None if size == 1 else world):
    # 2. the SCF over all ranks (one process: pyscf's own loop)
    if size > 1:
        distributed_mean_field(mf)
    else:
        mf.kernel()

    # 3. the factors, on the SCF's fit tiles (one process has none: own fit)
    handles = distributed_handles(mf)
    factors = separable_factors(mf, mol, auxbasis=auxbasis, numerics=numerics,
                                fit='rows', sliced=True,
                                fit_tiles=handles[0].fit_tiles() if handles else None)

    # 4. G0W0 on every orbital, then the singlet BSE
    omega_s, _, _, info = solve_bse_isdf(mf, mol, nocc, numerics=numerics,
                                         qp='G0W0', factors=factors,
                                         spin='singlet', tda=True)

    # 5. the triplet BSE on the same quasiparticle energies and W(0)
    omega_t, _, _, _ = solve_bse_isdf(mf, mol, nocc, numerics=numerics,
                                      qp=info['eps'], factors=factors,
                                      W_aux=info['W_aux'],
                                      W_aux_gauge=SEPARABLE_AUX_GAUGE,
                                      spin='triplet', tda=True)

if rank == 0:
    s1 = np.min(omega_s) * HARTREE_TO_EV
    t1 = np.min(omega_t) * HARTREE_TO_EV
    print(f'S1 = {s1:.3f} eV   T1 = {t1:.3f} eV   Delta-E_ST = {s1 - t1:.3f} eV   '
          f'({size} rank{"s" if size > 1 else ""})')
