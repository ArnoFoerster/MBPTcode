"""Numeric defaults shared by every layer: physical constants, tolerances, grid
sizes and memory knobs, each with the reason for its value."""
import math

# Physical constants. Defined here and nowhere else: import them, never re-spell
# the digits, so every route reports the same number. Each line says the CODATA
# adjustment its value is from. pyscf.data.nist holds older values for most of
# them (HARTREE2EV = 27.21138602); BOHR_TO_ANGSTROM is CODATA 2010, equal to
# nist.BOHR bitwise, so a geometry passes between pyscf and this code unchanged
# (GEOMETRIC_START_TOL relies on it).
HARTREE_TO_EV = 27.211386245988          # CODATA 2018
HARTREE_TO_KCAL = 627.509474             # CODATA 2018
BOHR_TO_ANGSTROM = 0.52917721092         # CODATA 2010 = pyscf nist.BOHR

# Bytes in one GB and MB in one GB (decimal, as pyscf's max_memory MB is 1e6
# bytes), for every memory estimate.
BYTES_PER_GB = 1e9
# float64 numbers per gigabyte, BYTES_PER_GB / 8: what a block budget in GB holds
FLOAT64_PER_GB = BYTES_PER_GB / 8
MB_PER_GB = 1000.0

# Auxiliary functions per chunk of a pyscf DF loop turned into MO factors
# (`pyscf_interface.mo_factor_block`): bounds the chunk's (nb, nao, nao) copy.
DF_MO_BLOCK = 200

# Imaginary frequencies of the O(N^4) imaginary-axis GW route
# (`GW.imaginary_axis`): its W(i omega) quadrature, minimax by default.
IMAGFREQ_NFREQ = 20

#: The imaginary-frequency grid types a quadrature may name: the tabulated
#: GreenX minimax grid or a mapped Gauss-Legendre grid. One list for every
#: choice of grid type, checked when the setting is made; for now the GW
#: density's outer grid (`numerics.gwdensity.grid`).
IMAGINARY_FREQUENCY_GRIDS = ('minimax', 'gauss_legendre')

# Defaults of `numerics.gwdensity` (`nfreq`, `grid`), which a run overrides
# there: the outer imaginary-frequency points of the GW density's dynamic
# integral (`GW.density_matrix`), on the minimax grid of [gap/2, span] of
# the particle-hole window. The integrand has structure on every scale from
# half the smallest particle-hole gap (the frontier |eps - mu|) to the
# largest transition energy, so what the grid must resolve is the ratio of
# that window, not the size of the system. It grows with deep core levels
# (heavier atoms), large basis sets and small gaps. A minimax grid is fitted
# to the window itself and follows it; a mapped Gauss-Legendre grid has a
# single scale (w0, near the gap) and loses the far end of a wide window,
# where the deep cores sit. On that window minimax 24 already reaches the
# route's floor (set elsewhere: the W grid and its fit) on every system
# studied, up to HBr and Br2 (span/gap up to 2900), and minimax 16 is within
# 1e-7 of it; the points are cheap next to the W build, so the default keeps
# a wide margin. 34, not 32: most rows of GreenX's 32-point
# frequency table miss their own target by 2-11 % (rows serving
# e_max/e_min = 5846-6665 and >= 10044), which a window of [gap/2, span]
# reaches on Br2/cc-pVDZ PBE0; every row of the 34-point table is sound.
GW_DENSITY_NFREQ = 34
GW_DENSITY_GRID = 'minimax'

# The Lorentzian fit of W_c(i w') on the W grid of the GW density's
# imaginary-frequency Sigma (`GW.imaginary_axis.fitted_self_energy_matrix_imaginary_axis`):
# one pole 2 Omega/(w'^2 + Omega^2) per W-grid point, the Omega log-spaced over
# [LOW * gap, HIGH * span] of the particle-hole window, and a Tikhonov
# regularization relative to the largest singular value squared of the
# (column-normalized) design matrix. Fixed, not user settings. The poles
# overlap, so without regularization the fit is rank-deficient and its
# amplitudes are fragile; the regularization only has to be large enough to
# fix them, and the density hardly depends on its value beyond that.
GW_DENSITY_W_FIT_LOW = 0.5
GW_DENSITY_W_FIT_HIGH = 2.0
GW_DENSITY_W_FIT_TIKHONOV = 1e-10

# Lorentzian broadening for self-energy denominators / spectral functions.
DEFAULT_BROADENING_ETA = 1e-3

# Relative eigenvalue floor of the Coulomb metric's square root, the gauge of
# the separable factors (D = M^T V^1/2): a direction below it is the metric's
# numerical null space and is dropped from the root rather than carried at
# the rounding level. It can sit this low because the root is never
# inverted: a small eigenvalue enters it as w^1/2, which is harmless.
AUX_METRIC_ROOT_FLOOR = 1e-12

# How negative, relative to the largest eigenvalue, a dressed metric v + vtilde
# may be before its root is refused. v + vtilde is a positive kernel, so a
# negative eigenvalue beyond rounding means the discretized reaction field
# over-screens the bare interaction: an error of the cavity or of eps, not a
# truncation to be dropped.
AUX_METRIC_INDEFINITE_TOL = 1e-10

# The bytes of auxiliary-metric eigensystems and roots `separable_ri` keeps,
# keyed by the metric's content (`metric_eigensystem`): a chain asks for the
# same (V + vtilde)^1/2 several times per geometry -- each factor, the
# reaction field's congruence, the D branch's root and its adjoint -- and the
# eigendecomposition is the cost. A metric too large for the budget is not
# kept; the row fit's `metric_root` never is.
METRIC_ROOT_CACHE_BYTES = 512 * 2**20

# The smallest dimension of a symmetric eigenproblem that every rank of a
# genuine MPI communicator solves together through ELPA (`elpa_eigh`) instead
# of rank 0 or every rank solving it alone: the auxiliary metric's factor,
# the ISDF metric root's decomposition and the SCF's generalized
# eigenproblem. ELPA and LAPACK agree to rounding,
# not to the bit, and ELPA's bits depend on the rank count. Below it, on one
# rank, or without pyelpa, the solve is the serial one, bit for bit. The
# default of `LayoutNumerics.shared_eigensolve_min`: None, off, so every such
# solve stays serial unless a run sets a dimension. With ELPA on, the DF
# metric's eigen-replacement moved the CzBN1 aug-cc-pVDZ ground state by 1e-5
# Ha for 27 s at 4 nodes and 2 s at 8.
SHARED_EIGENSOLVE_MIN_DIM = None

# Eigenvalues within this fraction of the largest |eigenvalue| of each other
# span one degenerate subspace for `eigenvector_gauge`, which takes the
# subspace's basis from its projector rather than from the solver.
EIGH_DEGENERATE_RTOL = 1e-10

# The largest OPENBLAS_NUM_THREADS a stock OpenBLAS build accepts. Its thread
# pool is sized at compile time (NUM_THREADS); asking for more can segfault
# mid-SCF. Every launcher that sets the thread environment clamps OpenBLAS to
# this while leaving OMP free to use the whole node.
OPENBLAS_MAX_THREADS = 128

# OpenMP's wait policy for a launch that sets none. An active (spinning) wait
# keeps every idle OpenMP thread on its core between parallel regions, where it
# competes with the BLAS pool and the Python thread; a passive wait sleeps.
# Only waiting changes: no sum is reordered, so no number moves.
OMP_WAIT_POLICY_DEFAULT = 'passive'

# Validated ISDF interpolation grids: {basis: {level: (A1, A2, A3, B1)}}, the
# Lebedev sub-shell replica counts measured to reach an accuracy; the only
# place a validated count is written down.
#
# A level is an accuracy target, not a size: the largest deviation of the lowest
# BSE roots from `solve_bse_df` at the same mean field, over sixteen molecules
# spanning H B C N O Si P S (fifteen at cc-pVQZ), singlets and triplets, with
# the roots matched between the two routes. G1 < 8 meV, G2 < 4 meV, G3 < 2 meV,
# at 6*A1 + 8*A2 + 12*A3 + 24*B1 points per atom. Each level is the cheapest
# rung of the ladder 8, 16, ... 72 (A1 = rung) that meets its target on both
# spins.
#
# The ladder is not monotone, so an entry licenses its own count and no other.
# A missing level is a refusal, not a fallback: nobody measured it, so a
# neighbouring level, a larger count and another basis are all equally
# unlicensed. aug-cc-pVQZ has no entry; cc-pVTZ G3 is the best rung although
# it measures 2.02 meV (glyoxal triplet) against 2 meV. Worst root error at the
# entry, meV: cc-pVDZ 16 6.79 / 24 1.94; aug-cc-pVDZ 16 6.66 / 24 1.86; cc-pVTZ
# 16 4.40 / 32 3.18 / 40 2.02; aug-cc-pVTZ 24 3.88 / 32 1.43; cc-pVQZ 32 3.81 /
# 64 1.41.
#
# 'GH' is not an accuracy target: it is the grid a finite-difference Hessian of
# an ISDF-K mean field is built on (`ISDF_HESSIAN_MIN_GRID`), set by the
# smoothness of the energy surface and not by the BSE roots: cc-pVDZ
# formaldehyde frequencies against density fitting are off by up to 93 cm^-1
# (HF) and 24 cm^-1 (B3LYP) at (24, 15, 9, 3), by 35 and 11 at (32, 20, 12, 4).
# The 'GH' radii are the ones the Hessian was validated on; do not re-optimize
# them for the BSE. A basis without a 'GH' entry has no validated Hessian grid.
# The target each level is validated to, in eV: G1 < 8, G2 < 4, G3 < 2 meV.
ISDF_GRID_ACCURACY_TARGET_EV = {'G1': 8e-3, 'G2': 4e-3, 'G3': 2e-3}

# The ISDF-vs-DF acceptance check of a geometry (`photophysics.df_check`).
# Its Davidson residual, Ha: the check decides a pass or a fail at the meV
# scale of the targets above, and two kernels are solved per spin per stage.
DF_CHECK_BSE_CONV_TOL = 1e-6
# The largest |eps_DF - eps_ISDF| on the explicit set, eV, that still proves
# the two mean fields order their orbitals alike (same functional; the ISDF-K
# and the J/K fit differ by a few meV).
DF_CHECK_ORBITAL_MATCH_TOL_EV = 5e-2
# Roots solved above the compared one, so the Davidson's last root is not it.
DF_CHECK_ROOTS_ABOVE_FOLLOWED = 3

# Orbitals listed on each side of the gap in a vertical record's
# quasiparticle spectrum, and the largest quasiparticle shifts (or the worst
# unrepresented orbital densities) a vertical record reports.
VERTICAL_FRONTIER_LISTED = 3
VERTICAL_WORST_LISTED = 8

# The production TADF run's command-line defaults (`photophysics.cli`), each
# named in --help. The functional of the chain (the factors' grid level has
# no default: --grid-accuracy is required); the BSE roots solved (above every
# reported one) and the roots reported per spin; the shape of the frozen
# quasiparticle shift beyond the explicit set.
TADF_REFERENCE = 'lrc-wpbeh'
TADF_NROOTS = 6
TADF_N_STATES = 3
TADF_OUTSIDE_SCISSOR = 'curve'
# Threads per rank, and the memory (MB) of a launch whose scheduler names no
# allocation.
TADF_THREADS = 2
TADF_ALLOCATION_MB = 100000
# The UISC rate model's defaults (`photophysics.declaration.UiscModel`): the
# promoting modes differenced, the dimensionless step each way, the lowest
# singlets and triplets of the coupling block, and the reorganization
# energies (eV) Samanta et al., J. Am. Chem. Soc. 139, 4042 (2017), Sec. 2
# scan with S = 0.
UISC_N_MODES = 12
UISC_DQ = 0.1
UISC_BLOCKS = (2, 2)
UISC_LAMBDA_SAMANTA_EV = (0.10, 0.20)
ISDF_GRID_ACCURACY = {
    'cc-pvdz':     {'G1': (16, 10, 6, 2), 'G2': (24, 15, 9, 3),
                    'G3': (24, 15, 9, 3), 'GH': (32, 20, 12, 4)},
    'cc-pvtz':     {'G1': (16, 10, 6, 2), 'G2': (32, 20, 12, 4),
                    'G3': (40, 25, 15, 5), 'GH': (40, 25, 15, 5)},
    'cc-pvqz':     {'G1': (32, 20, 12, 4), 'G2': (32, 20, 12, 4),
                    'G3': (64, 40, 24, 8)},
    'aug-cc-pvdz': {'G1': (16, 10, 6, 2), 'G2': (24, 15, 9, 3),
                    'G3': (24, 15, 9, 3)},
    'aug-cc-pvtz': {'G1': (24, 15, 9, 3), 'G2': (24, 15, 9, 3),
                    'G3': (32, 20, 12, 4), 'GH': (40, 25, 15, 5)},
    'def2-tzvpp':  {'G1': (40, 25, 15, 5), 'G2': (40, 25, 15, 5),
                    'G3': (40, 25, 15, 5)},
}

# The pivots per atom a named level carries at a basis: the floor of its
# default pivot count (`ao_product_fit.level_pivot_floor`), which still grows
# where the factors miss an orbital density. Only a named level carries it;
# explicit shell counts keep the default count (`pivot_count`); where the
# default per-atom count is as large, the floor changes nothing. At def2-TZVPP
# 200 points a atom leave the kernel error to the
# count, not the grid: SiCl2 15.3 meV at (40, 25, 15, 5) on 711 points, 1.0 at
# (32, 20, 12, 4) on 1200. Measured, PBE0/def2-TZVPP with def2-TZVPP-RI, DF
# mean field and DF G0W0 diagonal on both sides, three lowest singlets and
# triplets of BSE-TDA, worst |ISDF - DF| over twelve molecules holding H C N O
# F Si P S Cl Se Br: (40, 25, 15, 5) 0.68 meV at 400 a atom, 0.42 at 600;
# (24, 15, 9, 3) 1.1 meV at 400 and 2.0 at 600 where it builds, but its Se and
# Br factors are refused at 400 and Se's at 600. No def2-TZVPP level resolves
# the most diffuse virtual of a benzenoid ring: refused there, as every
# missed density is.
ISDF_GRID_PIVOTS_PER_ATOM = {
    'def2-tzvpp': {'G1': 400, 'G2': 400, 'G3': 400},
}

# Multi-start descents behind every grid tabulated above. A shipped radii row is
# keyed on its recipe as well as its counts, so the same counts found from one
# start are a different grid and not the one that was scored.
ISDF_GRID_N_START = 8

# Highest auxiliary angular momentum the ISDF interpolation grid represents.
ISDF_MAX_AUX_L = 5

# Auxiliary set standing in for an element the augmented RI family lacks, keyed
# (element, orbital basis). Mg has no aug-cc-pV{D,T}Z-ri. Lowest five BSE singlets
# of MgH2, MgF2, Mg(OH)2 against the autoaux set, Mg set varied, others genuine:
# cc-pVQZ-ri stays within 1.0 meV (cc-pVDZ-ri up to 3.9, cc-pVTZ-ri 1.7 at aug-DZ),
# and it reaches l = 5 = ISDF_MAX_AUX_L (src/Base/basis/ri_fallback.py).
ISDF_AUX_FALLBACK = {('Mg', 'aug-cc-pvdz'): 'cc-pvqz-ri',
                     ('Mg', 'aug-cc-pvtz'): 'cc-pvqz-ri'}

# CasidaSolver-only: TDA-shortcut threshold and omega^2 clipping before sqrt().
CASIDA_NUMERICAL_EPS = 1e-6

# Newton solve of the pair-channel Riccati equation B^+ + D T + T A + T B T = 0
# (ring-CCD / ladder-CCD amplitudes, LinearResponse/riccati.py): converged when
# max|residual| falls below the tolerance. Newton is quadratic from T = 0 for a
# stable channel, so the cap is a safeguard, not a budget.
RICCATI_CONV_TOL = 1e-10
RICCATI_MAX_ITER = 50
# The DF-streamed ladder amplitudes iterate Jacobi steps with DIIS instead of
# Newton (no pair-space Sylvester solve at scale): linear, not quadratic.
RICCATI_MAX_ITER_JACOBI = 200

# N^{-1/2} v by Lanczos (ADC/solve.py apply_inverse_sqrt), the Faddeev-ADC(3)
# metric turned into a plain symmetric eigenproblem vector by vector: stop when
# two successive Krylov approximations agree to tol*|v|. The metric is 1 + dN
# with dN small, so a handful of steps settle it; the cap is a safeguard.
INV_SQRT_LANCZOS_TOL = 1e-12
INV_SQRT_LANCZOS_MAX_STEPS = 100

# Chunk size for blocked exciton contractions (memory/speed tradeoff only).
DEFAULT_BLOCK_SIZE = 512

# Eigenvalue-self-consistent GW (evGW): the quasiparticle energies are
# reinjected into G and P0 and the cycle repeated until the set stops moving.
# The tolerance is on max |delta eps| in Hartree; 1e-5 is 0.27 meV, below the
# basis and grid errors of any quantity built on top.
EVGW_MAX_CYCLE = 30
EVGW_TOL = 1e-5
# Linear mixing eps <- (1 - d) eps_new + d eps_old. Zero is the plain fixed
# point; raise it only for a spectrum that oscillates, which happens when a
# level crosses another between cycles.
EVGW_DAMPING = 0.0
# DIIS subspace for the evGW fixed point, and the cycle it starts on. The first
# cycle is the whole mean-field-to-G0W0 jump, several eV and nothing like the
# later steps, so extrapolating through it hurts; DIIS takes over once the
# iteration is in the linear regime.
EVGW_DIIS_SIZE = 8
EVGW_DIIS_START = 2

# Quasiparticle-self-consistent GW (qsGW). The loop stops when HOMO and LUMO
# move by less than EVGW_TOL and the density by less than QSGW_DM_TOL,
# ||D' - D||_F / nmo, PySCF's criterion. The DIIS space is PySCF's qsGW one;
# QSGW_MIXING_LAMBDA is the new Hamiltonian's weight lambda in Kaplan's linear
# mixing (J. Chem. Theory Comput. 12, 2528 (2016), eq. 21, their 0.3), used
# only when mixing='linear'. QSGW_BLOCK_ELEMS bounds the (chunk, norb, nmo)
# buffers of the static self-energy builder: 2**24 doubles is 128 MB each.
QSGW_DM_TOL = 1e-6
QSGW_DIIS_SIZE = 10
QSGW_MIXING_LAMBDA = 0.3
QSGW_BLOCK_ELEMS = 2**24
# SRG flow parameter s of the qsGW static self-energy, in Hartree^-2 (Marie and
# Loos, JCTC 2023, doi 10.1021/acs.jctc.3c00281, eq. 44). A diagonal term with
# energy denominator a enters with weight 1 - exp(-2 a^2 s), above 0.99 for
# |a| > 4.1 eV at s = 100. Off the diagonal the kernel K(a, b) is at most
# (1 + sqrt 2) / (2 max(|a|, |b|)) at every s, so a virtual's near-pole terms
# stay out of its couplings to the occupied orbitals, the block that rotates the
# density; mode A carries them there at size 1/eta. Marie and Loos recommend
# 500 or 1000 (accuracy plateau from s = 50, judged from a HF start). On water
# cc-pVDZ from s = 200 up the high virtuals carry two self-consistent branches
# and PBE and PBE0 starts end 0.9 to 1.6 meV apart at the frontier; at s = 100
# they agree to 1e-4 meV, with HOMO and LUMO about 1 meV from s = 1000.
QSGW_SRG_FLOW = 100.0
# Relative error bound of the quadrature behind the SRG kernel,
# (1 - exp(-s lam)) / lam = int_0^s exp(-t lam) dt ~ sum_n w_n exp(-t_n lam):
# each term of Sigma~ is off by at most this fraction of itself.
QSGW_SRG_QUAD_TOL = 1e-7

# Defaults of `numerics.downfolding`, the static environment self-energy of the
# RPA downfolding (`EffectiveHamiltonian.Downfolding.methods.rpa`).
# The SRG flow parameter s of Sigma_bar^E, Hartree^-2 (Marie and Loos, JCTC
# 2023, doi 10.1021/acs.jctc.3c00281, eq. 44): Marie and Loos recommend 500
# to 1000 for their one-shot and self-consistent schemes. Separate from
# QSGW_SRG_FLOW: that one is held at 100 by the self-consistent qsGW loop's
# branch problems in the high virtuals, which a one-shot Sigma_bar^E on the
# active orbitals does not have. A term with denominators a, b is damped by
# 1 - exp(-(a^2 + b^2) s), so terms further than about 1/sqrt(2 s) = 0.03 Ha
# from a pole are kept whole.
DOWNFOLDING_SRG_S = 500.0
# The 'averaged' pole check warns of an active orbital energy within this many
# 1/sqrt(2 s) of the pole-free window's edge: beyond three such widths the SRG
# damping exp(-(a^2 + b^2) s) of every term is below exp(-9), so a
# regularization is not needed there; closer in, the undamped terms of
# 'averaged' (eta = 0) grow without bound.
DOWNFOLDING_POLE_MARGIN = 3.0
# The 'sigma_poles' check warns when the SRG damping moves an element of
# Sigma_bar^E by more than this, in Ha: max |Sigma_bar(s) - Sigma_bar(inf)|.
# The damping is the regularization at work, so a small one is expected;
# above this H_eff depends on the choice of srg_s at the level the code
# treats as significant elsewhere: the threshold of the continuation
# warning (DOWNFOLDING_SIGMA_CONTINUATION_WARN), which never fires for the
# same run, and the accuracy the route tests aim for. At 1e-6 the
# regularization itself is reported.
DOWNFOLDING_SRG_DAMPING_WARN = 1e-4
# The 'sigma_continuation' diagnostic of the imaginary-axis routes warns when
# two Pade fits of S^E on disjoint halves of the nodes (even- and
# odd-indexed) disagree by more than this, in Ha, at an element's evaluation
# point: the 1e-4 Ha target of the continued Sigma_bar^E. The
# spread is a lower-bound-type indicator, not an error bound: near the
# pole-free window's edge the continuation amplifies the small error of the
# sampled S^E (2e-8) and the spread falls short of the error by ten to
# twenty times (water/6-31G, occupied 3, 4 and virtual 5, 6, 12: 0.089 Ha
# from the edge, spread 3.6e-5 against an error of 7.0e-4; with the H
# positions at 0.95, 0.111 Ha, 3.0e-5 against 3.5e-4), so a quiet spread
# does not certify the result there; the guard near the edge is
# DOWNFOLDING_CONTINUATION_MARGIN. Elsewhere it can exceed the error
# (benzene (6,6): spread 1.2e-5, error 1.6e-7; water virtual 11 at 0.277 Ha:
# 1.9e-4, error 6.9e-5).
DOWNFOLDING_SIGMA_CONTINUATION_WARN = 1e-4
# The numerical routes (imagfrequency, space-time) warn of Sigma^E for an
# active orbital closer than this, in Ha, to the edge of the pole-free window
# (or pole_margin/sqrt(2 s), if larger), and compute it all the same: the
# Pade continuation from the imaginary axis loses accuracy towards the poles
# (3.5e-4 at 0.111 Ha and 7.0e-4 at 0.089 Ha from the edge, the comment of
# DOWNFOLDING_SIGMA_CONTINUATION_WARN above). Fixed by measurement, the
# error of Sigma_bar^E against casida on the same three-index object
# (srg_s = None, default numerics), against the active orbitals' smallest
# distance d to the window edge, over water/6-31G spaces along a symmetric
# O-H scan (0.6 to 1.3 of equilibrium) and benzene (6,6) cc-pVDZ spaces:
#   d (Ha)  error (Ha)   space (occupied | virtual), O-H scale
#   0.049   1.1e-3       water 3, 4 | 5, 6, 12, 1.10
#   0.089   7.0e-4       water 3, 4 | 5, 6, 12, 1.00
#   0.111   3.5e-4       water 3, 4 | 5, 6, 12, 0.95
#   0.143   3.4e-4       water 3, 4 | 5, 6, 12, 0.75
#   0.153   1.2e-4       water 3, 4 | 5, 6, 12, 0.85
#   0.162   1.1e-4       water 3, 4 | 5, 6, 12, 0.825  (the last above 1e-4)
#   0.171   8.7e-5       water 3, 4 | 5, 6, 12, 0.80
#   0.190   7.6e-5       water 3, 4 | 5, 6, 11, 0.75
#   0.277   6.9e-5       water 3, 4 | 5, 6, 11, 0.80
#   0.41-0.65  <= 1.7e-5 water 3, 4 | 5, 6, 9 / 10 / 11 and 2, 4 | 5, 6, 8
#   0.078   1.2e-5       benzene 16, 19, 20 | 21, 22, 35
#   0.316   1.6e-7       benzene 16, 19, 20 | 21, 22, 29 (the pi space)
# Every case beyond d = 0.17 meets 1e-4 (some much closer do too, e.g. a
# water high virtual whose nearest pole carries a small residue: 1.5e-6 at
# d = 0.001, so the distance is a sufficient, not a sharp, criterion); 0.26
# is 1.5 times that.
# Space-time samples S^E as imagfrequency does (the Lorentzian fit of W on
# its own ISDF factors), so the margin is the same. The scan repeated there
# (water, NH3, benzene in cc-pVDZ, G1 grid, 160 spaces) compares with casida
# on the RI factors, so it holds the ISDF fit of the integrals as well:
# beyond 0.26 Ha at most 4.2e-5 (water), 8.2e-6 (NH3) and 8.5e-5 (benzene).
# The continuation error alone, against casida on the same ISDF factors, was
# checked on 5 spaces (three of benzene, two of NH3, none of water): at
# most 9.3e-7. Sampling the space-time
# GW self-energy through its imaginary-time quadrature instead left 1e-7 of
# noise on the nodes and errors of 1e-4 to 5e-4 for orbitals far from the
# gap at any distance; that sampler is not used.
DOWNFOLDING_CONTINUATION_MARGIN = 0.26
# Omega_min of the pole-free window on the numerical routes (imagfrequency,
# space-time), which diagonalize nothing, is the lowest root of the full
# Casida problem, found by a Lanczos iteration that never builds it
# (`rpa.lowest_excitation`). The seed of its start vector. The vector is
# pseudo-random because it has to overlap with the lowest root: one with
# equal weights on degenerate pairs is orthogonal to their antisymmetric
# combinations, and such a combination can be the lowest root, since its
# transition density vanishes and the Coulomb kernel leaves it at the
# orbital-energy gap. N2 in symmetry-adapted orbitals is the case:
# pi_x -> pi*_y minus pi_y -> pi*_x, where an equal-weight start returned
# the next root, 0.056 Ha (6-31G) and 0.049 Ha (cc-pVDZ) too high. The seed
# is fixed so that Omega_min is the same number on every run.
DOWNFOLDING_OMEGA_LANCZOS_SEED = 0
# Working set, in GB, of one block of excitations of the SRG Sigma_bar^E
# (`rpa.srg_self_energy`, Eq. 44) when numerics.layout.tile_gb is None: the
# kernel (D_tr + D_ur)/(D_tr^2 + D_ur^2) [1 - exp(-(D_tr^2 + D_ur^2) s)] is
# (nexc, n_act, n_act, n_r), and whole, with its four other temporaries,
# about 5 GB on benzene/cc-pVTZ (10,10) (nexc 5103, n_r 254), where the
# residues w are 0.1 GB and X+Y 0.2 GB. A quarter GB keeps the block below
# what the casida route already holds, and still hundreds of excitations
# (246 there), so the loop costs nothing; the block moves only the memory
# and the order of the sum over excitations.
DOWNFOLDING_SIGMA_TILE_GB = 0.25

# Energy convergence of the active-space exact diagonalization (pyscf FCI);
# tight because its densities land in a gradient, not only its energy.
FCI_CONV_TOL = 1e-13

# The spin penalty of the active-space FCI at a requested total spin
# (`solve(..., spin=2S)`), Eh: pyscf's fci.addons.fix_spin_ at Ms = S adds
# shift (S^2 - S(S+1)), zero on the requested spin and lifting every higher
# S' by shift [S'(S'+1) - S(S+1)]: 2 Eh from a singlet to a triplet, 4 Eh
# from a triplet to a quintet. pyscf's default, 0.2, lifts a triplet by 0.4
# Eh only, which on H4/sto-3g left the lowest triplet below the fourth
# singlet (tests/test_active_space_solver.py); 0.5 sufficed there.
# FCI_SPIN_SQUARE_TOL: how far <S^2> of a returned root may be from S(S+1);
# a root beyond it is of another spin and is refused, its energy carrying the
# penalty.
FCI_SPIN_PENALTY_SHIFT = 1.0
FCI_SPIN_SQUARE_TOL = 1e-6

# The active-space DMRG (block2): bond dimension, sweep count, the noise added
# in the sweeps and the tolerance of its Davidson.
DMRG_BOND_DIM = 500
DMRG_N_SWEEPS = 20
DMRG_NOISE = 1e-4
DMRG_DAVIDSON_TOL = 1e-12

# The active-space coupled cluster (pyscf's CCSDT / CCSDTQ): the amplitude
# iteration stops when the energy moves by less than CC_ACTIVE_ENERGY_TOL and
# the residual norm is below CC_ACTIVE_RESIDUAL_TOL, or after
# CC_ACTIVE_MAX_CYCLE cycles; its Hartree-Fock reference in the active space
# converges to CC_ACTIVE_SCF_TOL within CC_ACTIVE_SCF_MAX_CYCLE cycles.
CC_ACTIVE_ENERGY_TOL = 1e-10
CC_ACTIVE_RESIDUAL_TOL = 1e-8
CC_ACTIVE_MAX_CYCLE = 200
CC_ACTIVE_SCF_TOL = 1e-12
CC_ACTIVE_SCF_MAX_CYCLE = 200

# |element| below which an active-space vertex counts as absent, or a spin or
# Hermiticity residual of the effective Hamiltonian as round-off.
ACTIVE_SPACE_VERTEX_TOL = 1e-10

# The direct DF exchange diagonal (`qp_solve._df_direct_exchange_diagonal`):
# natural occupations of the density below DF_EXCHANGE_OCCUPATION_FLOOR times
# the largest, and Coulomb-metric eigenvalues below DF_EXCHANGE_METRIC_FLOOR
# times the largest, are dropped.
DF_EXCHANGE_OCCUPATION_FLOOR = 1e-10
DF_EXCHANGE_METRIC_FLOOR = 1e-12

# The (A - B) probe (`LinearResponse.probe`): its residual tolerance, and the
# looser tolerances a sign-only probe tries first, stopping at the first that
# proves the sign (theta -+ |r| clear of zero).
AMB_PROBE_TOL = 1e-6
AMB_PROBE_SIGN_TOLS = (1e-2, 1e-3, 1e-4)

# The static correction's relaxed density on the tighter tolerance of a
# correlated force.
CORRELATION_CPHF_TOL = 1e-10

# QP root-finding (src/Solvers/qp_equation.py).
QP_GRAPHICAL_TOL = 1e-8
QP_GRAPHICAL_N_OMEGA = 150
QP_GRAPHICAL_MAX_BISECTION = 100
# Central-difference step (Hartree) for dSigma/dw when evaluating Z.
QP_Z_DERIV_STEP = 1e-3
# <S^2> above S(S+1) by more than this on an unrestricted reference is warned:
# the quasiparticle energies of a spin-contaminated determinant describe a
# mixture of spin states, which no correction downstream undoes.
UHF_SPIN_CONTAMINATION_WARN = 0.1

# Singlet/triplet factor on the bare exchange kernel of a Casida/BSE problem:
# kappa (ia|jb) with kappa = 2 for a singlet and 0 for a triplet.
KAPPA = {'singlet': 2.0, 'triplet': 0.0}

# Working-set budget in GB for the tiled (M, M) intermediates of the ISDF
# routes: the polarizability sweep and the BSE block action. Memory only; the
# flop count is unchanged.
ISDF_TILE_GB = 4.0

# The most grid rows a (rows, M) tile of an (M, M) intermediate holds
# (`space_time.square_tile_rows`): the polarizability's Green's functions, their
# adjoints and the BSE's factorized adjoint. Above it no rank forms an (M, M)
# array whole, whatever ISDF_TILE_GB allows (at M = 10000 the budget alone gives
# every row); at or below it the tiles are the budget's, the same bits. A tile of
# 2048 rows at M = 15000 is 0.25 GB.
ISDF_SQUARE_TILE_ROWS = 2048

# Grid rows of one work item of the static polarizability's sweep
# (`space_time.static_chi0`), a run of rows of one grid tile. The sweep has no
# time axis to deal over the ranks, and a grid of 9000 points has five tiles of
# ISDF_SQUARE_TILE_ROWS: in runs of 256 rows it has 36 items. Fixed, never
# derived from the rank count, as the tiles are: chi0(0) is the same calls,
# added in the same order, at every rank count.
STATIC_CHI0_ROWS = 256

# Grid points per tile of the row-distributed ISDF fit (`fit_rows`): the Gram
# tiles, the Cholesky panels and diagonal blocks, the substitution blocks, the
# three-centre contraction and the projections all run on tiles of this edge,
# owned block-cyclically. Fixed, never derived from the rank count: a GEMM's
# bits depend on its call shape, so the same tile sequence whoever owns it is
# what makes the factor, the solve and D bitwise identical at every rank
# count. 256 cuts the 14200 points of a 70-atom emitter's fit into 56 tiles, so
# that 64 ranks still share the tile work (512 left 36 of them idle); the
# trailing update's inner dimension is one BLAS panel.
FIT_CHOLESKY_BLOCK = 256

# Share of the fit's working set (`fit_settings` 'block_memory_gb') one shell
# run's block of three-centre integrals may take in the AO-product fit's
# projection and its adjoint (`ao_product_fit.fit_shell_runs`); the rest holds
# the half-transformed tiles formed from it.
AO_PRODUCT_BLOCK_SHARE = 0.25

# A pair of shells counts on a tile of fit points where the product of their
# lengths |X_gM| |X_gN| reaches this share of |X_g|^2, the square of the row's
# norm, at a point g of the tile. A shell counts as large within AO_LIVE_NEAR
# bohr of its atom (it can vanish by symmetry at a nucleus, and its gradient does
# not). The AO-product fit and its adjoint leave the other pairs of the tile out
# (`ao_product_fit.shell_heights`, `live_pairs`). The floor is no accuracy
# setting: the pairs just below it number up to 1e5 on a tile of a large
# molecule, and even with one sign they add up to no more than the rounding of
# the sums they would enter. Nothing is gained by raising it, since the reach of
# a Gaussian grows with the root of the floor's logarithm only.
AO_LIVE_FLOOR = 1e-20
AO_LIVE_NEAR = 1.0

# Groups of a tile's points a shell's height is kept for (`shell_heights`): eight
# directions about each of up to four atoms. Two shells on opposite sides of a
# tile are both large on it and nowhere at the same point, which one height a
# tile could not tell; more groups than these would tell little more.
AO_LIVE_GROUPS = 32

# Where more than this share of the pairs of a run is live on a tile, the pass
# multiplies all of them: gathering the live ones would cost what they save. The
# shells of a run share one block of partners by the same rule.
AO_LIVE_SHARE = 0.9

# Auxiliary functions of an accumulated (mn|P)_bar brought into the derivative
# integrals' memory order at once (`ao_product_fit_adjoint._run_force`): eight
# cache lines of a row, so each thread holds a small copy of its share.
AO_PRODUCT_TRANSPOSED_AUX = 64

# How an ISDF fit is realized: 'replicated', the whole fit on every rank
# (`fit_M_streaming`), or 'rows', `separable_ri.fit_rows` by the grid-row tiles
# above. A realization, not a functional: both solve one estimator, the Gram
# matrix over every product pair and F D^T over the screened pairs.
FIT_REALIZATIONS = ('replicated', 'rows')

# GB of float64 the fit adjoint formed whole may hold on one rank: the test set
# over every product pair and the auxiliaries, (M, nao*n2 + naux), three times
# (D_test, its adjoint, one temporary), F of the same width and the whole
# (nao, nao, naux) three-centre tensor with its adjoint, estimated before any
# is allocated (`isdf_derivatives.whole_fit_adjoint_gb`). The size grows as
# M * nao^2 and does not divide by the rank count, since every rank forms it.
# Above the cap the whole form refuses and names the row fit, whose adjoint
# runs in the fit's grid-row tiles (`fit='rows'`).
WHOLE_FIT_ADJOINT_MAX_GB = 256.0

# What the ISDF fit is trained on (`IsdfNumerics.test_set`). 'duchemin_blase':
# every AO times the AOs up to l_max_second plus the auxiliary functions, the
# residual on the RI coefficients (Duchemin and Blase, JCP 150, 174120 (2019)).
# 'ao_products': every AO product chi_m chi_n and nothing else, the residual in
# the Coulomb metric (`ao_product_fit`). On augmented bases the first misses the
# densities of near-null AO combinations, and a BSE on such factors binds a
# spurious root (CBP, LRC-wPBEh/aug-cc-pVDZ in the full basis: S1 2.6 eV below
# DF-RI at 27528 points, on the tabulated G3 grid and on pivoted points alike);
# the second puts every root within 0.5 meV of DF-RI at 9000 pivoted points.
# A grid named without a test set (a level, counts or radii) is 'ao_products'
# on points pivoted by ISDF_PIVOT_FRACTION / ISDF_PIVOT_POINTS_PER_ATOM; the
# first is reached only by naming it.
ISDF_DUCHEMIN_BLASE = 'duchemin_blase'
ISDF_AO_PRODUCTS = 'ao_products'
ISDF_TEST_SETS = (ISDF_DUCHEMIN_BLASE, ISDF_AO_PRODUCTS)
#: The test set a named grid means where none is named.
ISDF_DEFAULT_TEST_SET = ISDF_AO_PRODUCTS

# The parent grid points are hard-pivoted from (`IsdfNumerics.pivot_points`):
# the tabulated atomic grid of the level or counts with every sub-shell's radii
# resampled this many times as densely (log r interpolated over the sorted
# radii, the optimized clustering kept). Two was measured: on CBP and PXZ-TRZ
# (aug-cc-pVDZ, about 55000 parent points) the pivot reaches DF-RI within
# 0.6 meV at 9000-10000 points.
ISDF_PIVOT_PARENT_FACTOR = 2

# The pivoted point count where none is asked for (`ao_product_fit.pivot_count`):
# max(ISDF_PIVOT_FRACTION x the parent, ISDF_PIVOT_POINTS_PER_ATOM x the atoms),
# at most the parent. The tabulated levels' parents hold the same points for
# every element (G3 x2: 888 per atom, G1 x2: 592), so at them the per-atom
# count decides. Measured, LRC-wPBEh/aug-cc-pVDZ full basis, lowest three
# singlets and triplets on the DF-RI Kohn-Sham diagonal, worst |ISDF - DF-RI|:
# CBP (62 atoms) 0.45 meV at 9000, 0.17 at 11000; PXZ-TRZ (60) 0.57 at 10000,
# 0.10 at 15000; DMABN (21) 0.91 at 3500, 0.71 at 5000. The per-atom count is
# 400 because the pivot's choice among near-tied points is noise: every
# diagonal of its balanced Gram matrix is 1 + reg, so rounding and the parent's
# row order decide part of the selection. At 200 a atom a mere reordering of
# the parent's rows moved the ISDF-K S0 energy by 3-6 meV (CH2O aug-cc-pVDZ,
# 800 points) and by 6.3 meV max-min over six orders (tpaph2cn aug-cc-pVDZ,
# 9800 points); at 400 a atom it moves CH2O by 0.06 meV at most. The S0
# energy difference between a molecule's S0 and S1 minima, against DF-JKFIT
# (DMABN aug-cc-pVDZ, LRC-wPBEh), is 13.2 meV at 175 a atom, 2.1 at 275 and
# 0.15 at 400.
ISDF_PIVOT_FRACTION = 0.16
ISDF_PIVOT_POINTS_PER_ATOM = 400

# The factor a default pivot count grows by where the factors miss an orbital
# density (`ao_product_fit.grown_pivot_count`): the points are pivoted again
# with this many times as many, at most the parent, and checked again; only
# the whole parent is refused. Measured on cc-pVTZ high virtuals (LRC-wPBEh,
# G0W0/BSE-TDA, S1 and T1): ketene moves 1.0 / 0.8 meV from the default to
# 3000 points and 0.1 / 0.0 meV from 3000 to 6000; propynal, refused at the
# default, moves 0.1 meV from 3000 to 6000.
ISDF_PIVOT_GROWTH = 2

# GB of the pivot's factor columns one rank may hold (`ao_product_fit.pivot_gb`):
# count x (the parent rows it owns) float64; the parent's Gram matrix is never
# formed. About 16 GB over the ranks at 20000 of 100000 parent points (a
# 119-atom molecule in aug-cc-pVDZ). Above it the pivot is refused before
# anything is formed: run it over more ranks.
ISDF_PIVOT_MAX_GB = 64.0

# Points the blocked pivot (`ao_product_fit.column_pivots`) takes as
# candidates for one block: their residual Gram matrix is formed and pivoted
# until its largest residual falls below the best point outside them.
ISDF_PIVOT_CANDIDATES = 1024

# The most a composed force may move, in Ha/Bohr, when the Casida-level seeds
# its fold reads change by one ulp per element: 1e-9 of a 0.1 Ha/Bohr force.
# A fit adjoint formed from single solves of the Gram matrix (cond ~ 2e8)
# carries such a change to ~1e-12 on water/cc-pVDZ, whole fit and row fit
# alike; applying G^-1 twice to an (nk, nk) product would carry it to ~1e-8.
FIT_ADJOINT_ULP_RESPONSE_MAX = 1e-10

# How far, in Ha/Bohr and Ha, a composed force and its energy over ranks may
# sit from the same calculation serially on the same mean field. A rank split
# re-associates the reductions -- chi0(0) behind the static W, the tau and
# frequency sweeps, the Davidson's products -- which moves their results by a
# few ulp; the chain carries an ulp change of what reaches its fold to at most
# FIT_ADJOINT_ULP_RESPONSE_MAX (water/cc-pVDZ: 8e-13 to 1.5e-12 Ha/Bohr at 2
# and 3 ranks), and a total energy of ~100 Ha by up to a few hundred of its
# ulp: the non-equilibrium solvated chain at 2 ranks reaches 2e-12 Ha on some
# CPU/BLAS types while its forces still agree to 1e-12 Ha/Bohr.
# It assumes the factors themselves are not re-associated: the fit's
# three-centre sum is one block on the molecules gated here, and where a rank
# split cuts it, its last bits reach the force through the fit's Gram matrix
# (cond ~ 2e8) at ~1e-8, as a one-BLAS-thread repeat does (FIT_REALIZATION_
# FORCE_TOL).
RANK_SPLIT_FORCE_TOL = 1e-10
RANK_SPLIT_ENERGY_TOL = 5e-12

# How far a force may move between two mean fields each converged to
# SCF_DIFFERENTIABLE_GRAD_TOL (two SCF runs, or the SCF divided over ranks
# against the serial one). Their orbitals differ by at most ~that / gap,
# 4e-11 for gaps above 0.25 Ha; the factors D depend on the geometry alone and
# do not move; the force is linear in the orbital difference with
# coefficients the size of the one-electron derivative integrals, below
# 10 Ha/Bohr per unit density on these molecules: 4e-10, with headroom.
CONVERGED_SCF_FORCE_TOL = 1e-9

# How far a force may move between two realizations of the one ISDF fit
# (the replicated fit_M and the tiled row fit, or the fit with its
# arithmetic re-associated). Both solve the Gram matrix of cond ~ 2e8, so
# they agree in D only to cond(G) u ~ 3e-8 relative, in its near-null space;
# a force reads D through branches below 1 Ha/Bohr here, so it moves by at
# most ~3e-8 (water/cc-pVDZ: 1.5e-8 row fit against whole, 7.9e-9 under a
# one-BLAS-thread repeat). A different estimator -- the Gram matrix over the
# screened pairs alone -- moves it by 1e-3.
FIT_REALIZATION_FORCE_TOL = 1e-7
# The same for a total energy, in Ha. An energy reads D through the products
# the fit reproduces (Z = D D^T contracted with densities), which the Gram
# matrix's near-null space does not reach to first order: the two
# realizations' 3e-8 relative in D moves a ~100 Ha energy by ~1e-12 (water/
# cc-pVDZ: 9.1e-13 row fit against whole on a shape-skewed BLAS).
FIT_REALIZATION_ENERGY_TOL = 1e-10
# The same, relative to its norm, for D itself and for the fit branch
# contracted with RANDOM adjoints, both of which reach the Gram matrix's
# near-null space, where the two blockings agree only to cond(G) u ~ 3e-8 per
# solve; the branch applies the solve on both sides of G_bar: 6e-8, here
# with headroom for the denser grids' cond(G) (water/cc-pVDZ: D 2.4e-8, the
# branch 2.5e-8). A different estimator moves either by ~1e-3.
FIT_REALIZATION_REL_TOL = 1e-6
# The same, relative, for what reads D through the products the fit
# reproduces -- W(0), the quasiparticle and the BSE energies: second order in
# the near-null-space difference, plus their solvers' own convergence
# (W(0) 1.5e-13, the BSE roots 4.8e-11 on ethylene/cc-pVDZ).
FIT_REALIZATION_OBSERVABLE_REL_TOL = 1e-9

# How far a sum of well-conditioned terms (one sign or a few orders apart),
# re-associated over grid tiles, may move relative to its result: N u for
# N ~ 1e3 grid points, ~1e-13; 1e-12 with headroom (1e-14 measured on the
# collocation adjoint and X_mo^T X_bar).
REASSOCIATED_SUM_REL_TOL = 1e-12

# How many times the replicated fit's own reassociation response a different
# realization of the same fit may sit from it. The response is measured on the
# run: the replicated fit re-run with its three-centre blocks cut per shell and
# accumulated in reverse order, which moves D, the quasiparticle energies, W(0)
# and the BSE roots by what one reordering of an eps-level sum costs once the
# balanced Gram matrix (cond ~ 1e8) amplifies it. The row-distributed fit
# differs from the replicated one by several such reorderings at once (Gram
# tiles, a blocked Cholesky, per-tile contractions), so its distance is a few
# responses; ten covers that and still fails a defect, which moves the fit by
# whole digits.
FIT_REASSOCIATION_K = 10
# Floor on the measured reassociation response the distance is divided by: a
# grid on which reordering a sum happens to move a number by an ulp would
# otherwise turn a 1e-12 realization difference into a ratio of thousands.
# The row fit and the replicated fit differ by 1.3e-12 relative on the BSE root
# there; a defect moves the fit by whole digits.
FIT_REASSOCIATION_FLOOR = 2e-13

# How many times a measured repeat or reassociation response of a number that
# number may move when a comparison spans two SCF runs, two threaded pyscf K
# builds or a sum reduced in another order. pyscf's OpenMP GEMM (`lib.ddot`)
# adds its K-split partials in thread-arrival order, so at 16 threads no pyscf
# result repeats bit for bit, and a fixed tolerance gates one machine's BLAS
# rather than the method; the response is measured where the comparison runs
# (the serial force re-associated on one BLAS thread, or the spread of repeated
# evaluations on one mean field). Three puts the BSE@GW excitation force's gate
# at 5.4e-8 Ha/Bohr on water/cc-pVDZ, where that response is 1.8e-8.
COMPOSED_GRAD_K = 3

# How far a Casida vector may sit from <X|X> - <Y|Y> = 1 before a consumer
# refuses it. Loose enough for a Davidson root at conv_tol 1e-5, tight enough
# that pySCF's 1/2 can never pass: that factor of two is invisible in every
# excitation energy and squared in every oscillator strength.
CASIDA_NORM_TOL = 1e-4

# GiB of the per-block intermediates of the static second-order GW kernel on the
# GPU (`linear_response.static_second_order_kernel_df`, layout.device 'gpu'): every
# block over virtuals is capped where its intermediates reach this, beside the
# pair-sized accumulators and the DF factors, which it does not count. It moves
# the memory and the GEMM shapes only, never a number beyond the summation order.
BSE2_GPU_BLOCK_GB = 16.0

# Closest a classical polarizable site may sit to a QM nucleus, in Bohr. The
# exact folding of W onto the QM region holds only where the two subsystems'
# orbitals do not overlap (Li, D'Avino, Duchemin, Beljonne and Blase, Phys.
# Rev. B 97, 035108 (2018), Sec. II C), and nothing damps the field integral
# between a site and the QM charge: a site the density reaches answers a field
# the induced-dipole model has no physics for and drives v + vtilde indefinite.
# Two heavy atoms in van der Waals contact are about 3.4 Angstrom apart, which
# is the closest an MM centre comes to a QM one in any site list the model
# describes.
MIN_SITE_TO_QM_DISTANCE = 3.4 / BOHR_TO_ANGSTROM

# Uniform field strength in a.u. for the finite-field dipole derivative that
# gives a molecule's polarizability. Central in the field, so the leading error
# is the cubic hyperpolarizability term; 1e-3 keeps that far below the 10 %
# spread between classical site models calibrated against it (Li et al., J.
# Phys. Chem. Lett. 7, 2814 (2016)) and far above the dipole's SCF noise.
POLARIZABILITY_FIELD = 1e-3

# SCF convergence for a calibration polarizability. The finite-field dipole
# derivative divides by 2e-3 a.u., so a dipole converged to 1e-9 already puts
# 1e-6 Bohr^3 of noise on alpha; the same tolerance is held for the analytic
# response so that the two levels of theory differ by their kernel and by
# nothing else.
POLARIZABILITY_SCF_TOL = 1e-12

# Density-direction step for the reaction field's cross term in a correlated
# gradient (src/environments/pcm_derivatives.py). The solvation energy is quadratic in
# the density it is built from, so the central difference this scales carries
# no truncation error and the value is a conditioning choice only (measured
# step-independent to 3e-15 from 1e-1 down to 1e-3).
PCM_CROSS_TERM_STEP = 1e-2

# Contour deformation of the GW self-energy
# (src/SingleReference/GW/contour_deformation.py). A pole of G at
# |omega - eps_q| below RESIDUE_ON_CONTOUR_TOL counts as on the contour.
# QP_POLE_OFFSET is how far toward the chemical potential from its orbital
# energy a state's start point lies, where the pole condition and the
# residue backend's frequency margin are read before any root is known
# (`qp_equation.qp_start`). The integral term takes its singular part in
# closed form (`cd_integral_weights`), so Sigma is continuous through every
# orbital energy and the root search needs no distance from them.
RESIDUE_ON_CONTOUR_TOL = 1e-10
QP_POLE_OFFSET = 1e-3
# Margin (Hartree) past the residue frequencies of the root search's start that the
# tau grid must carry for the Laplace residue backend to be chosen: the root
# moves by the quasiparticle correction, a few tenths of an eV to 2 eV.
RESIDUE_FREQ_MARGIN = 0.1
# Gauss-Legendre points on the imaginary-frequency integral of the dRPA
# correlation energy in the space-time route; converged to 1e-8 Ha at 40.
RPA_ENERGY_NFREQ = 40
# Minimax points on the same integral where the grid is minimax
# (`rpa_energy.rpa_correlation_energy_imaginary_axis`): the GreenX tables
# stop at 34, and 20 minimax points already match the Casida trace to 1e-6 Ha.
RPA_ENERGY_NFREQ_MINIMAX = 20
# Gauss-Legendre points on the imaginary-frequency half of a contour
# deformation, for a quasiparticle set with a state on the quadrature routes.
# The grid is never resized: the Lorentzian a pole of G puts at nu = 0 is
# integrated in closed form.
CD_NFREQ = 64
# Contour-deformation points for a quasiparticle set the pole model carries
# whole (every state on the sum-over-poles route or a frozen scissor): that
# Sigma is analytic in omega, so the grid only feeds the fit. Against 512
# points (formaldehyde, acrolein and DMABN, gas and toluene, at
# LRC-wPBEh/cc-pVDZ; ethylene HF with 24 poles; admitted window): from 32
# points up every S1 and T1 is within 0.034 meV and the frontier
# quasiparticle within 0.009 meV; at 24, acrolein T1 is 0.12 meV off. The
# deepest explicit state (the occupied scissor probe) converges slower, 44 meV
# off at 32 and 15 meV at 64.
CD_NFREQ_SOP = 32
# Imaginary-time points behind the contour-deformation grid. The cosine
# transform onto the imaginary-frequency quadrature would be converged at 18;
# a residue asks the same grid for the cosh transform at a real frequency w',
# which reaches down to gap - w' and needs the wider range these points buy.
CD_NTAU = 24

# Root tolerance (Ha) and step cap of the bracket-safeguarded refinement of a
# bracketed quasiparticle root with a closed-form slope, on every route of the
# one root finder (`Solvers.qp_equation.find_qp_root`). The root is
# converged far tighter than an energy needs because the gradient chain
# differentiates the equation at that root: a residual of 1e-6 leaves Z and
# every adjoint that multiplies it off by the same relative amount.
QP_ROOT_TOL = 1e-11
QP_ROOT_MAX_ITER = 100

# Relative cutoff on the eigenvalues of S = C_ov C_ov^T when the auxiliary-boson
# (AB-G0W0) basis is built (src/SingleReference/GW/auxiliary_bosons.py). The
# auxiliary basis is rank-deficient whenever naux exceeds the rank of the
# particle-hole space, and the small eigenvalues are noise that S^{-1/2} would
# amplify.
AB_RCOND = 1e-10

# Below this fraction of the lowest auxiliary pole, a denominator of the
# sum-over-poles self-energy (src/SingleReference/GW/sum_over_poles.py) is
# resonant rather than compressible and the value is not to be believed.
SOP_CLEARANCE_MIN = 0.05
# Least-squares cutoff of the auxiliary-pole fit. F is a Cauchy-like matrix and
# is ill-conditioned by construction once the poles crowd; the cutoff is what
# keeps the amplitudes of a near-degenerate pair finite.
SOP_FIT_RCOND = 1e-12
# Relative distance below which the vector fit's poles are merged into one
# (`sum_over_poles.merge_poles`), before every relocation pass and after the
# last. Zeros of the fit's weight that fall below the particle-hole gap are
# clipped onto it, and a complex pair keeps its real part, so poles pile onto
# one position and the pole basis F gets duplicate columns (cond ~1e16 on
# water/cc-pVDZ at CD_NFREQ_SOP points): the least squares is rank-deficient,
# the next relocation is decided by rounding, and a one-ulp change of W_c can
# move a pole by 43%. Merged, F has cond <= 1.4e6, but the relocation itself
# stays sensitive: its first pass solves a weight least squares of cond 1e11
# to 6e12 on the log-spaced start, so W_c 1e-12 apart (relative) gives poles
# 1e-5 to 1e-2 apart after the five passes and quasiparticle energies 2.5e-10
# Ha apart (water/cc-pVDZ, PBE0, the row fit against the whole fit). Frozen
# poles make the surface one function of W_c; two realizations of it agree to
# that floor, and to ~1e-12 on shared poles.
# Two poles a relative delta apart have kernel columns a relative delta apart,
# so the data cannot tell them apart below ~delta; one pole at their mean
# u = Om^2 changes the model by O(delta^2) of their amplitude, 1e-6 at 1e-3,
# below the 32-point model's own error. At 32 points S1 and T1 sit within
# 0.006 meV of 512 (formaldehyde, acrolein; LRC-wPBEh/cc-pVDZ, admitted
# window); without the merge formaldehyde is 3.1 and 16.9 meV off, a branch of
# the fit. The merged set keeps fewer poles (8-12 of 12) and is not refilled
# to M: thioformaldehyde's HOMO-1 quasiparticle sits 0.038 meV from the
# contour at 64 points.
# The production fit (`sop_from_wc`, on every column summed over each
# degenerate block) merges once, after the last pass: merged before every pass
# its early passes lose poles for good, and on water's LUMO+2 (LRC-wPBEh/
# cc-pVDZ, PCM toluene) the 9 left put one on the gap and the root becomes a
# satellite of Z 0.014. Merged at the end, 37 quasiparticles of water,
# acetaldehyde, s-triazine and HNO sit within 2.2e-4 Ha (RMS 5.4e-5) of
# explicit residues, against 3.1e-2 (RMS 5.4e-3) for the fit to every eighth
# column merged per pass, and a 1e-12 relative change of W_c moves a root by at
# most 1.7e-9 Ha (2.7e-8 for that fit), with no change in the pole count.
SOP_POLE_MERGE_TOL = 1e-3
# The support an off-diagonal element Sigma^c_pq of the pole model is fitted
# on (`qp_window.element_support`). A diagonal element is fitted with every
# residue >= 0 (`sum_over_poles.nonnegative_support`), as a diagonal
# correlation self-energy's are; an off-diagonal element's residues w_ps w_qs
# have either sign, so it is fitted without a constraint: 'all' on every
# placed pole; 'union' on the active poles of either orbital where the two
# share one set of poles (a degenerate block) and on the orbital's own active
# poles otherwise. 'all': on glyoxal's 1Au (aug-cc-pVTZ, BHandHLYP) the
# narrower 'union' support turns a Kohn-Sham pair block's Z indefinite
# (eigenvalue -3.0) where every pole keeps it positive; forces and excitation
# energies of the two differ by 3e-9 or less.
SOP_OFFDIAGONAL_SUPPORT = 'all'
# Iterations a pole of the non-negative residue fit's NNLS
# (`sum_over_poles._nonnegative_fit`) before the bounded-variable least squares
# takes over; scipy's default, three, can stop the active-set loop on a nearly
# dependent pole basis (ethylene HF/cc-pVDZ) before it settles.
SOP_NNLS_MAXITER_PER_POLE = 50
# Factor by which a group's common-pole fit loosens the merge tolerance while
# its pole basis is worse conditioned than its log-spaced start's
# (`group_poles`). Poles a few percent apart are not resolved on the
# imaginary-frequency grid: the union of acetaldehyde's pair's own fits has a
# condition number of 4.6e17, where the fit's pseudoinverse truncates by
# round-off and the force misses its finite difference by 1e-7.
SOP_GROUP_MERGE_STEP = 1.25

# Auxiliary poles by default, set by the gradient rather than the energy: the
# energy is converged at 8 and the derivative needs 12.
SOP_N_POLES = 12
# Largest pole strength below which an orbital's freshly fitted pole model is
# taken to have lost its quasiparticle, and the orbital's poles are frozen on
# the log-spaced start instead (no relocation; `QuasiparticleSet.
# freeze_qp_branch`, flagged 'sop_qp_root_refit'). The vector fit places its
# poles where W_c's data cannot pin them, and a set that misses the region of
# a valence orbital's quasiparticle leaves only satellites of the pole comb
# (acetaldehyde/cc-pVDZ, PBE0: largest Z 0.008 at -0.852 Ha, the root of Z
# 0.87 at -0.489 Ha on the log-spaced poles). Far below QP_WINDOW_Z_MIN, which
# demotes an orbital whose quasiparticle is weak: a weak one is physics, a
# model with none at all is the fit. The same bound tells a satellite from a
# weak quasiparticle on a branch a walk pinned (`qp_equation.find_qp_root`):
# a pinned root at or below it is left for a quasiparticle beside it.
SOP_QP_REFIT_Z_MIN = 0.1
# Largest distance, eV, between the root an orbital takes on the log-spaced
# start poles (the pole fit having lost its quasiparticle) and the analytic
# continuation's quasiparticle shift of the same orbital, beyond which the
# root is the comb's and no quasiparticle, whatever its pole strength: such
# an orbital leaves the window when it is an edge and is refused inside it
# (`QuasiparticleSet.freeze_outside_curve`). HPO/def2-TZVPP, BHLYP, orbital
# 14: +6.40 eV on the start poles at Z 0.70 against +1.34 eV at Z 0.955, a gap
# of 5.1 eV; pyrazine T1, PBE0, window edge 28: +5.93 eV against the next
# knot's +1.59 eV, 4.3 eV. The continuation's shifts of the orbitals beside
# them spread by 0.15 eV (HPO, +1.29 to +1.43 eV over the first 10 eV) and
# 0.25 eV (pyrazine, +1.53 to +1.76 eV), so one eV sits between the spread of
# the quasiparticles and the gaps of the combs, five times the one and a
# quarter of the other.
QP_FALLBACK_AC_AGREE_EV = 1.0
# The census of a followed orbital's frozen pole model at a displaced geometry
# (`sum_over_poles.pole_model_census`): every root within QP_MODEL_CENSUS_HA of
# the bare level. An exact G0W0 self-energy is a positive-weight pole sum, so
# each root's Z lies in (0, 1] and the weights sum to at most one; a frozen fit
# with signed amplitudes, far from its reference, can break both. A root of Z
# above 1 + QP_MODEL_Z_SLACK or below -QP_MODEL_Z_SLACK, or weights summing
# above QP_MODEL_WEIGHT_SUM_MAX, refuses the evaluation as a lost model
# (`QuasiparticleModelLost`), which refits. Measured on benzene-TCNE/water,
# cc-pVDZ, G0W0@PBE0, in a scheme-B S2 loop's field: roots of Z 1.77 (weights
# summing to 2.56), 0.97 at a place the exact self-energy has none (sum 1.59),
# -0.34, -0.68 and -0.23, none of them a root of the exact self-energy. Small
# negative satellites are normal in a signed fit and harmless: acetone's S_a2
# PBE0 walk (def2-TZVPP) carries roots of Z -0.016 to -0.051 and once 1.08
# beside a sound quasiparticle (Z 0.87), and a slack of 0.01 refused its
# steps until the walk stopped; the slack clears those with a margin.
QP_MODEL_CENSUS_HA = 0.3
QP_MODEL_Z_SLACK = 0.2
QP_MODEL_WEIGHT_SUM_MAX = 1.3
# Fit an orbital's auxiliary poles (`sum_over_poles.fit_poles`) on every n-th
# of its W_c data columns, after the columns of each degenerate block are
# summed (SOP_FIT_BLOCK_TOL). Every column: a subset is not invariant under a
# rotation of degenerate orbitals into each other, so at a stride of 8 the
# two members of an s-triazine e-pair (PBE0/cc-pVDZ, SOP chain) get
# quasiparticle corrections 6e-4 to 7.5e-4 Ha apart. The fit eliminates the
# amplitudes before each solve, so its least squares has n_poles unknowns and
# is linear in the columns kept: every column costs 0.2-1% of a forward
# evaluation more than every eighth. `QPNumerics.sop_stride` overrides it
# for a study.
SOP_FIT_STRIDE = 1

# Smallest pole strength Z a valence-window orbital must have to keep an
# explicitly solved quasiparticle energy on the BSE diagonal
# (src/SingleReference/GW/qp_states.py). A root below it carries less than half
# the spectral weight of the state, so what was solved is a satellite rather
# than the quasiparticle, and the orbital is better served by the frozen
# scissor.
QP_WINDOW_Z_MIN = 0.5

# Ha: how far the eigenvalue of an orbital's block of the one-body operator the
# BSE reads (diag(eps_qp) + the quasiparticle Hamiltonian's off-diagonal
# elements) may lie from the orbital's own root before a quasiparticle surface
# of that orbital (`ExcitedStateChain.quasiparticle`) takes the block
# eigenvalue in place of the single solve (`_coupled_level`). 1e-6 Ha
# (0.03 meV) keeps the single solve under the couplings of a few 1e-4 meV a
# symmetric molecule's rows carry; the surface steps by at most this where a
# coupling sets in.
QP_SINGLE_LEVEL_BLOCK_TOL = 1e-6

# Root tolerance (Ha) of `GW.quasi_boson.QPqb.quasiparticle_root`, the dense
# route's largest-weight root of w = eps_p + Sigma_pp(w): the bracket width it
# is refined to, and the budget of couplings it may drop before bracketing. By
# Weyl's inequality, removing couplings of total norm sqrt(sum W^2) from the
# arrowhead supermatrix moves every root by at most that norm, so dropping the
# weakest poles while the norm stays below this moves the answer by no more
# than the solve itself resolves. What goes is the symmetry-forbidden poles,
# |W| ~ 1e-17, whose roots sit closer to their pole than w can resolve. The
# same 1e-12 as `QPqb.solve_diag`'s followed root, so both rules converge alike.
QB_QP_ROOT_TOL = 1e-12

# The weakest pole a followed root's bracket may be named by (`qp_equation.bracket_labels`,
# `PoleSum.follow_root`), relative to the largest weight of that orbital's pole sum. The pole
# sum itself keeps every pole `QB_QP_ROOT_TOL` keeps; only the labels skip the weaker ones. A
# coupling zero by symmetry leaves a weight set by machine noise (measured on linear cyanogen
# up to 1e-13 of the largest), and which of those survive the prune moves with the BLAS and the
# machine: a bracket named by one followed noise onto another branch. Real couplings
# start near 1e-11 there; a pole this weak moves the root by w / |root - pole| where it comes
# and goes, far below the root tolerance.
QB_LABEL_WEIGHT_FLOOR = 1e-10

# Within a followed bracket (`PoleSum.follow_root`), a root of pole strength below this fraction
# of the bracket's largest is the satellite a weak pole splits off, not a candidate.
QB_FOLLOW_Z_RATIO = 1e-3

# A bracketed Newton step below the root tolerance (`qp_equation.root_between`
# and `_bracketed_newton`, the pole-sum and sampled equations alike) ends the
# search only if f at the step's end is at most this fraction of f at its
# start, or at most QP_NEWTON_F_FLOOR (`step_contracted`): a step that is
# small because f' is huge beside a weak pole, with f still far from zero, is
# no root. A converged step contracts f quadratically, so the bar costs a good
# root nothing (acetylene trans-bent 3 degrees, orbital 18, a pole of weight
# 1e-16 at 0.487185 Ha beside the root at 0.4845: the step was 3e-15 Ha with
# f = 2.9e-3).
QP_NEWTON_CONTRACTION = 0.5
QP_NEWTON_F_FLOOR = 1e-13

# Bytes of one (intervals x poles) block of `Solvers.qp_equation.end_value_bounds`,
# the pruning pass of the largest-weight root search: an orbital can hold
# hundreds of thousands of poles, so a block is a few rows of them.
QB_QP_END_BLOCK_BYTES = 64 << 20

# The enclosure that lets the largest-weight root search pass over most
# intervals without the full end-value sum
# (`Solvers.qp_equation.enclosed_end_value_bounds`): the poles on each side of
# an end summed exactly, the runs of farther poles about 1/CELLS of their
# distance in count, and the widening, relative to the sum of magnitudes, that
# keeps the enclosure above the rounding of both sums (each well under 1e-12
# of it at a million poles). An interval it cannot pass over gets the exact
# bound, so none of the three changes which roots are solved.
QB_QP_ENCLOSURE_NEAR = 32
QB_QP_ENCLOSURE_CELLS = 8
QB_QP_ENCLOSURE_SLACK = 1e-9

# Bytes of one block of orbital pairs times poles in the quasi-boson
# quasiparticle Hamiltonian's couplings (`gradients.gwbse.quasi_boson_hamiltonian`):
# in the 'full' mode the pairs number norb^2 / 2, so the couplings are summed a
# block of pairs at a time rather than over a (pairs, poles) array.
QB_PAIR_BLOCK_BYTES = 1 << 30

# The bare Laplace quadrature error a residue frequency must be carried to
# before the cosh transform of proj(tau) may stand in for an explicit chi0(w')
# (src/SingleReference/GW/real_screening.py::LaplaceRealScreening). It gates a
# representation, not an iteration: the transform is exact only while every
# pair energy d -/+ w' still lies inside the grid's fitted 1/y range, and past
# that the residue is not inaccurate but meaningless.
LAPLACE_SCREENING_TOL = 1e-8

# Upfolded BSE: dense diagonalization below this Hamiltonian dimension
# (src/SingleReference/BSE/bse_upfolded.py).
UPFOLDED_BSE_DENSE_LIMIT = 4000

# BSE Casida solver: dense below this occupied-virtual pair count, the
# matrix-free ISDF/DF Davidson above (12000 pairs is ~1.2 GB per block).
# `solve_bse`'s solver='auto' compares BSE_DENSE_MAX_GB against
# 2 * n_ov**2 * 8 bytes, the dense route's own (A, B) storage; TDA is not
# exempt, since the dense route builds B whether or not `tda` is set and only
# the eigensolver drops it. BSE_DENSE_MAX_GB is the memory form
# of BSE_DENSE_MAX_NOV so the two spellings of the boundary cannot drift apart.
BSE_DENSE_MAX_NOV = 12000
BSE_DENSE_MAX_GB = 2 * BSE_DENSE_MAX_NOV**2 * 8 / BYTES_PER_GB

# Working-set cap for one block of AO derivative integrals (grad mu nu|lam sig)
# in the analytic gradient assembly (src/gradients/grad_engine.py); memory
# only, the flop count is unchanged.
DERIV_BLOCK_BYTES = 2 << 30

# Ha. The static <p|Sigma_x - v_xc|p> shift vanishes on a Hartree-Fock
# reference, where v_xc is Sigma_x, but only analytically: evaluated there it
# is round-off, while a Kohn-Sham reference carries tenths of a Hartree. A
# gradient route that cannot differentiate the shift must therefore ask
# whether one is present by magnitude and not by nonzeroness, a shift this
# size having no force.
XC_SHIFT_GRADIENT_TOL = 1e-10

# Ha/Bohr. Two evaluations of one ISDF gradient agree to this and no better:
# a quasiparticle root re-solved from a frozen seed lands one ulp (1e-16 Ha) from the
# unseeded root, and the interpolative fit's conditioning turns that into
# 4e-9 Ha/Bohr on water. A gate that asks for bitwise equality of two such
# gradients is asking for a property the arithmetic does not have.
ISDF_GRADIENT_FLOOR = 1e-8
# Ha/Bohr. A force against the finite difference of its own energy on
# formaldehyde/cc-pVDZ at the default and G1 counts, on the BSE-selected radii
# of the shipped table: measured 1.2e-8 to 2.9e-8, where the radii of the table
# before gave below ISDF_GRADIENT_FLOOR. Read only by the tests that measure it
# (test_one_fit_forces_follow_their_energy, test_mean_field_force_tiles); every
# other gate stays at the floor.
ISDF_ROW_FORCE_ENERGY_TOL = 4e-8

# Nuclear finite-difference step (Bohr) for the gradient/derivative-coupling
# layer: the finite-difference gradient of a surface and the derivative
# couplings by eigenvector overlap.
NUCLEAR_FD_STEP = 1e-3
# Steps (Bohr) of the spin-orbit operator's own nuclear derivative at a fixed density
# (properties.spin_orbit.richardson_operator_derivative), inside the complete derivative
# of a GW-BSE element (properties.spin_vibronic, direct='complete') and the remainder D
# of an ADC(2) one (properties.adc2_spin_vibronic): Richardson over (h, 2h), each term
# on its own step. (One central step of 1e-3 Bohr of the whole operator, which ADC(2)
# took before, sits in the X2C noise: 3e-3 relative on twisted formaldehyde, and up to
# 3e-2 of the Herzberg-Teller dV/dQ on TPA-Ph2CN.) The two-electron mean-field term and the Breit-Pauli and Koseki
# one-electron terms are integrals: on twisted formaldehyde/cc-pVDZ their Richardson
# derivative scatters by 2e-9 relative at h = 5e-3 to 1e-2 Bohr, with an O(h^4) error
# of 3e-8 at 2e-2. The X2C one-electron term carries its decoupling's ~1e-12 Ha per
# element, which a difference divides by h: 1.4e-6 / h relative there (3.5e-5 at
# 4e-2), so it takes the longer step, where the O(h^4) error is 5e-7.
SOC_OPERATOR_RICHARDSON_STEP = 1e-2
# How far (Hartree) a rebuilt spectrum's roots may lie from those a held minimum
# records before its spin-orbit derivatives are redone on it
# (photophysics.method_stages, redo_soc_derivatives): the same geometry and
# settings reconverge to the roots' tolerance, far inside this; a larger
# difference is another spectrum and refuses.
SOC_REDO_ROOT_TOL = 1e-7
SOC_OPERATOR_RICHARDSON_STEP_X2C = 4e-2
# The relative scatter of each term's Richardson difference at those steps, measured
# there and recorded with every derivative that used them.
SOC_OPERATOR_RICHARDSON_FLOOR = 2e-9
SOC_OPERATOR_RICHARDSON_FLOOR_X2C = 3e-5
#: The noise of one spin-orbit matrix element (Hartree) of each one-electron
#: operator: X2C's decoupling leaves ~1e-12 per element (properties.
#: adc2_spin_vibronic), Breit-Pauli is analytic. A finite-difference slope of a
#: Condon element within VIB_SOC_NOISE_FACTOR of its operator's floor is noise
#: (photophysics.method_stages, the vib stage's 'vib_derivative_noise').
VIB_SOC_ELEMENT_NOISE = {'x2c': 1e-12, 'breit-pauli': 1e-15}
VIB_SOC_NOISE_FACTOR = 100.0
#: The Richardson error estimate of the vib stage's dominant |dV/dq| (from dq
#: and dq/2) above which that slope is flagged, relative.
VIB_DQ_RICHARDSON_MAX = 1e-2

# Convergence of the orbital-response (Z-vector) equation of every relaxed
# density and every force (src/Base/pyscf/cphf.py; the multipliers'
# antisym(Y_E + Y[fold(Lambda)]) = 0 of src/gradients/multipliers.py too):
# lgmres runs to an absolute residual of this times max(1, |rhs|).
ORBITAL_MULTIPLIER_TOL = 1e-11

# The most operator applications of that lgmres solve, each a Coulomb and an
# exchange build (`ScfNumerics.multiplier_max_iter`), read at every restart, of
# up to 31 applications. Reaching it is a numerical event: the iterate of the
# lowest residual is returned, warned about and flagged
# 'orbital_response_not_converged'.
ORBITAL_MULTIPLIER_MAX_ITER = 3000

# Two orbital energies closer than this make a degenerate pair, whose rotation
# the equation cannot determine. The pair is projected out of the solve; its
# right-hand side must vanish by symmetry and is asserted to.
ORBITAL_MULTIPLIER_DEGENERACY_TOL = 1e-8

# Two orbital energies closer than this are one degenerate pair to a derivative
# coupling between excited states (`orbital_coupling.coupling_degenerate_pairs`):
# both of its terms hold the pair's rotation at zero, the interstate element's
# multiplier solve and the configuration term alike, since a canonical rotation
# there divides numerical noise by numerical noise. Above the splitting the XC
# grid gives a symmetry-degenerate pair (up to about 2e-6 Ha on s-triazine and
# benzene, PBE0, cc-pVDZ and aug-cc-pVDZ, grid level 4) and below the closest
# gap between orbitals of different energy measured there (about 1e-5 Ha).
COUPLING_DEGENERACY_TOL = 1e-5

# Orbitals m whose energies chain within this are one block to the pole
# placement (`sum_over_poles.degenerate_column_sums`): their W_c columns
# (pm|W_c|pm) are summed before the fit. A rotation of a degenerate block
# mixes its columns with cross terms, which is no orthogonal map of the
# columns, so the poles fitted to them one by one depend on the basis the
# mean field hands over (s-triazine, PBE0/cc-pVDZ, an e-pair turned by 45
# degrees: S1 moves 1.4e-7 Ha, another pair's correction 1.8e-6 Ha); their
# sum is invariant (4e-12 Ha). The XC grid splits a symmetry pair by up to
# about 2e-6 Ha (COUPLING_DEGENERACY_TOL), so the bar is that one. Summing
# near-degenerate columns that are not a symmetry block only coarsens the
# placement: the amplitudes are still fitted to every column. Against
# explicit residues (s-triazine, diagonal mode) the summed placement takes
# S1's error from 1.7e-5 to 2.2e-6 Ha and the largest orbital's (26) from
# 9.1e-3 to 1.2e-3 Ha.
SOP_FIT_BLOCK_TOL = COUPLING_DEGENERACY_TOL

# Acceptance threshold on the converged residual, relative to max(1, |rhs|).
# It guards against a silently wrong Lagrangian: an lgmres that stagnates
# short of `ORBITAL_MULTIPLIER_TOL` still returns info=0.
ORBITAL_MULTIPLIER_RESIDUAL_TOL = 1e-7

# A multiplier solve whose true residual is below ORBITAL_MULTIPLIER_RESIDUAL_TOL
# ends at the first lgmres outer cycle that lowers it by less than this ratio:
# the matvec's round-off floor lies above ORBITAL_MULTIPLIER_TOL, and lgmres
# would restart there to its iteration ceiling. Measured on DMABN
# aug-cc-pVDZ, LRC-wPBEh, density-fitted, the gas-phase kernel on a toluene
# mean field (overlap eigenvalues down to 1.4e-6): true residual 4.3e-11,
# 1.9e-11, 1.8e-11, 1.4e-11 after outer cycles 2, 3, 5 and 10 against a
# tolerance of 1e-11, with 7 s per matvec on four ranks; a solve that reaches
# its tolerance is unchanged to the bit.
ORBITAL_MULTIPLIER_STALL_RATIO = 0.1

# The same solve also ends at the outer cycle whose true residual is, by this
# share, the operator's error on that cycle's own Krylov vectors
# (`krylov.floor_share`): most of the residual is then the operator's round-off.
# Measured on LRC-wPBEh/aug-cc-pVDZ ISDF forces: 1.0 on an acridone-type
# emitter and on aniline, 0.2 to 0.4 and 0.02 where the next cycle reaches the
# tolerance (benzaldehyde, acrolein). A further cycle can still lower the
# residual: on the emitter from 2.3e-9 to 8.2e-10 at four ranks and from 3.0e-9
# to 2.8e-9 at two, on aniline by 5 to 20 %. The stop gives that up, so it
# counts only up to ORBITAL_MULTIPLIER_STALL_RATIO times the acceptance
# threshold.
ORBITAL_MULTIPLIER_FLOOR_SHARE = 0.5

# A multiplier solve whose round-off floor lies above
# ORBITAL_MULTIPLIER_RESIDUAL_TOL ends at the first restart whose residual is
# above this times the lowest before it and, by the share above, the operator's
# round-off (which has to be above the threshold itself where the residual still
# fell); the iterate of the lowest residual is returned, warned about and
# flagged. Measured on an acridine-type emitter (984
# orbitals, BHLYP, aug-cc-pVDZ, ISDF, the relaxed density of the dRPA
# energy): 2.6e-7 at the first restart, then 1.5e-7 to 6.5e-7 without a trend
# over thirteen more, the share 1.0 at each, the dipole of the density the same
# to 4e-8 e bohr. On such a floor a residual falls below the threshold by
# chance, after one restart or after forty. In 316 solves of ten walks of four
# emitters whose first restart ended above the threshold, at 1.1e-7 to 6.1e-7,
# the second ended at 0.35 to 3.4 times that residual (median 0.92), at the
# cost of eleven more applications.
ORBITAL_MULTIPLIER_FLOOR_GAIN = 0.5

# A block solve of many orbital-response equations (`cphf.solve_many`) drops
# the new search directions whose image lies in the span of the others within
# this ratio: the singular values of what is left of the images outside the
# space, against the largest whole image.
BLOCK_SOLVE_DEPENDENCE_TOL = 1e-6

# BSE Casida solver on the gradient chain: the ISDF Davidson's root count and
# residual tolerance. Tighter than the solver's own default because
# Hellmann-Feynman reads the eigenvectors and their convergence lands in the
# force directly.
BSE_DAVIDSON_NROOTS = 5
BSE_DAVIDSON_CONV_TOL = 1e-8
# Residual |r| a root the force reads needs, where the Davidson stopped above
# BSE_DAVIDSON_CONV_TOL: its eigenvector error is |r| over the gap to the
# roots outside the trial space, and the force moves by it at first order.
# On C1 ethylene/cc-pVDZ (SOP chain, 5 roots spanning 0.073 Ha) the S1 force
# moves by 7e-3 |r| Ha/Bohr down to the fit's floor, 3e-9 at |r| = 1e-7; a
# spectrum ten times denser keeps 1e-7 under ISDF_GRADIENT_FLOOR.
BSE_FORCE_RESIDUAL_TOL = 1e-7
# A Casida eigenvector's sign is fixed by its largest |X| element, positive;
# elements within this relative distance of the largest are a tie, broken by
# the lowest index, so that a symmetry-equal pair whose magnitudes differ only
# by rounding does not decide the sign by its last bits.
CASIDA_PHASE_TIE_TOL = 1e-8

# Coulomb-metric fit error at which an ISDF atomic grid has stopped being a
# coarse grid and become a failed fit; see `separable_ri.optimize_atomic_radii`.
ISDF_FIT_ERROR_FAILED = 1.0

# Working-set cap for one block of the three-centre integral (mu nu|P) when the
# ISDF fit gathers its test-set pairs; memory only, the integrals are unchanged.
THREE_CENTER_BLOCK_BYTES = 2 << 30

# Auxiliary functions per tile of the fitted Fock skeleton
# (`gradients.skeleton_tiles`): tile t of consecutive auxiliary shells is rank
# t % size's, and its (mu nu|P) and derivative integrals are made, contracted
# and dropped in slabs of the first AO index under THREE_CENTER_BLOCK_BYTES.
# Fixed by the basis, never by the rank count, so each tile's contribution is
# the same bits whoever computes it. A tile of the exchange's
# L = (mu nu|P) C_occ holds nao * nocc * SKELETON_AUX_TILE doubles, and the
# auxiliary set splits into naux / SKELETON_AUX_TILE tiles, several a rank on
# a large system.
SKELETON_AUX_TILE = 32

# AO functions per tile of the four-centre exchange skeleton's derivative pass
# (`gradients.skeleton_tiles.exchange_skeleton_tiled`): runs of consecutive
# shells, tile t rank t % size's, so each rank's rows interleave every part of
# the molecule (a screened row's cost differs between atoms by far more than
# its AO count says), and the tiles' (natm, 3) addends are added in tile order.
# Fixed by the basis, never by the rank count: the same bits at every rank
# count. At nao 1300 this is some 160 tiles.
SKELETON_EXCHANGE_TILE = 8

# Occupied orbitals per column block of the fitted exchange skeleton's metric
# solve (`gradients.skeleton_tiles.FittedFockSkeleton`): Kt = V^-1 L and
# At = Kt g are taken one block of whole occupied orbitals at a time, a rank's
# blocks one contiguous run, and the blocks' (naux, naux) terms of
# <g Kt^P, Kt^Q> add in block order. Fixed by nocc, never by the rank count, so
# every block is the same call shapes and bits on whichever rank holds it. A
# rank holds one (naux, naux) term per block it owns until the sum passes it.
SKELETON_EXCHANGE_OCC_BLOCK = 4

# Points per tile of the xc skeleton's Becke-grid sum (`gradients.skeleton_tiles`,
# `xc_grid_skeleton`): tile t of the mean field's own sorted grid is rank
# t % size's, a multiple of pyscf's 56-point screening block. Fixed by the
# grid, never by the rank count or the free memory, so each tile's addend is
# the same bits whoever computes it. One tile holds the AO values to second
# order, 10 * nao * XC_SKELETON_TILE doubles.
XC_SKELETON_TILE = 1008

# Points per tile of the moving grid's nuclear derivatives in an analytic
# Hessian (`gradients.xc_grid_derivatives`), and the memory (GB) above which a
# tile shrinks: it holds the AOs' derivatives to third order, 20 nao doubles a
# point, and the cell functions' gradients, 9 natm^2.
XC_DERIVATIVE_TILE = 4000
XC_DERIVATIVE_TILE_GB = 2.0

# Memory a dense analytic Hessian (`DenseRPASurface.hessian`) may take before
# it is refused: it holds the four-index first-derivative integrals of every
# atom (3 natm nao^4 doubles) beside a few four-index temporaries.
DENSE_HESSIAN_MAX_GB = 16.0
# Memory (GB) the tangents of the three-centre projection take for one batch
# of directions in the analytic derivatives of an AO-product fit
# (`gradients.ao_fit_second`), and as much again for the adjoints of the batch;
# a batch that does not hold every direction costs one more pass over the
# three-centre integrals.
FIT_TANGENTS_MAX_GB = 6.0

# A followed BSE root closer than this to another root (Ha) is degenerate: its
# excitation energy is a cusp where a displacement splits the pair and has no
# second derivative, so its analytic Hessian is refused.
BSE_HESSIAN_DEGENERATE_ROOT_TOL = 1e-5

# A followed BSE root closer than this to another root (Ha) is flagged
# ('hessian_near_degenerate_state'): its Hessian is exact but carries the
# inverse of the gap through the root's vector tangent.
BSE_HESSIAN_NEAR_DEGENERATE_ROOT_TOL = 1e-3

# The conjugate-gradient solve of a followed BSE root's vector tangent outside
# the roots a matrix-free solve holds (`gwbse.df_omega_tangent`): the relative
# residual it stops at and its iteration ceiling.
BSE_HESSIAN_CG_TOL = 1e-10
BSE_HESSIAN_CG_MAXITER = 500

# The displacement (Bohr, on the atom that moves most) of the central difference
# an analytic Hessian takes of an interpolated factorization and of its fit
# adjoint at fixed orbitals (`gradients.isdf_second_derivative`), extrapolated
# over it and its half: the truncation falls as the fourth power, the fit's
# rounding grows as the inverse (1e-5 Ha/Bohr^2 at 2e-4). The force of an
# interpolation with more points than orbital products is stiff: on
# formaldehyde / cc-pVDZ with the 1600 points of the GH grid an element of 0.689
# reads 0.681 from 5e-3, and is converged to 3e-5 from 1e-3.
ISDF_FIT_DERIVATIVE_STEP = 1e-3
# The extrapolation's correction (Ha/Bohr^2) above which that difference of a
# force is flagged; what is left after it was 50 times smaller where it was
# 1.7e-3.
ISDF_FIT_DERIVATIVE_TOL = 5e-3

# The bound on the frequency error (cm^-1) a soft mode's residual may leave, and
# the iterations of the Davidson solve on Hessian products (`properties.low_modes`).
LOW_MODE_TOL_CM = 0.1
# The modes followed beside those asked for, one a symmetry species at least, are
# converged to LOW_MODE_LEAD_TOL_CM: far enough to show a softer mode behind them.
LOW_MODE_MAXITER = 20
LOW_MODE_LEAD_TOL_CM = 10.0

# Two modes whose coupling in a symmetric force field is below this fraction of
# the geometric mean of their own elements are taken as different symmetry species
# (`properties.low_modes`), and two of one species whose curvatures differ by less
# than the second fraction as degenerate. A geometry symmetric to 1e-4 leaves
# couplings of about that size; a species split in two costs one more direction.
# Modes whose curvatures follow each other within the third fraction may be mixed
# across species by a relative noise of 1e-6 in the Hessian, by less than the first
# fraction beyond it.
LOW_MODE_COUPLING_TOL = 1e-2
LOW_MODE_DEGENERACY_REL = 2e-2
LOW_MODE_MIXING_REL = 1e-3

# Two canonical orbitals of one side closer than this (Ha) have no canonical
# rotation between them along a coordinate (its denominator is their gap): a
# Hessian whose target is defined on the canonical orbitals refuses them. The
# force's own projection: above it the force takes the canonical solve, and
# so does the Hessian, with no hold.
HESSIAN_DEGENERATE_ORBITAL_TOL = ORBITAL_MULTIPLIER_DEGENERACY_TOL

# Geometries whose rebuilt environment a gradient chain retains. The reuse is
# within one geometry (an energy and a gradient ask for the reaction field
# several times at the point they are evaluated at); there is none across
# geometries, since a finite-difference sweep or a relaxation visits each one
# once.
ENVIRONMENT_CACHE_SIZE = 2

# Orbital-gradient ceiling max |F_ia| for a trustworthy gradient Lagrangian,
# which assumes the occupied-virtual Fock block vanishes, and for a state
# model's relaxed density and Hellmann-Feynman force (STATE_MODEL_SCF_GRAD_TOL
# is this ceiling under its callers' name). Symmetry hides a violation: a
# symmetric molecule looks converged and is wrong in the fourth digit of the
# force.
SCF_GRAD_TOL = 1e-9

# The floor stop of the solvation loop's SCF (`scf_convergence.
# GradientFloorStop`, installed by `state_models.HFState`). The orbital
# gradient of a large mean field built on a fitted exchange and a quadrature
# grid can stall at a floor of a few SCF_GRAD_TOL, where the loop would spend
# the rest of its cycle cap without lowering it. The SCF is accepted there
# (and flagged 'scf_grad_floor') when its last SCF_GRAD_FLOOR_CYCLES cycles
# all have |g| below SCF_GRAD_FLOOR_FACTOR x conv_tol_grad and |dE| below
# SCF_GRAD_FLOOR_FACTOR x conv_tol, and the smallest |g| among them is not
# below SCF_GRAD_FLOOR_DROP x the smallest |g| before them: a converging loop
# lowers |g| by far more than that in a few cycles. The residual gradient
# enters a force and its orbital response linearly, so a factor of ten on
# SCF_GRAD_TOL stays below what a walk resolves.
SCF_GRAD_FLOOR_FACTOR = 10.0
SCF_GRAD_FLOOR_CYCLES = 5
SCF_GRAD_FLOOR_DROP = 0.8

# What a mean field is converged to when only an energy is taken from it. An
# energy test at 1e-14 is at or below the noise floor of an
# exchange-correlation quadrature grid, so a Kohn-Sham reference spends its
# cycles chasing grid noise -- several times the cycles this pair takes, for
# the same excitation energy. Hartree-Fock carries no grid and does not care
# either way.
SCF_ENERGY_CONV_TOL = 1e-10
SCF_ENERGY_GRAD_TOL = 1e-7

# Orbital-gradient norms |g| = ||2 F_vo||_F at which an SCF's record notes the
# first cycle below: the energy-only threshold, the force path's, and two
# decades between.
SCF_HISTORY_GRAD_MARKS = (1e-7, 1e-9, 1e-11)

# Bohr. Largest atomic displacement over which an SCF along a walk starts
# from the previous geometry's converged density rather than the atomic
# guess: optimizer steps and finite-difference displacements are below the
# optimizer's trust ceiling of 0.5 Bohr; a reoriented copy of the molecule is
# not, and starts afresh.
SCF_WARM_START_MAX_SHIFT = 0.5

# The second-order finish of an SCF (`scf_convergence.newton_finished`):
# pyscf's DIIS loop is run to an orbital gradient of SCF_NEWTON_FINISH_FROM
# with the energy-only conv_tol (SCF_ENERGY_CONV_TOL), then exact Newton steps on the orbital
# Hessian take it to the mean field's own conv_tol_grad. Each step solves
# H x = -g by preconditioned conjugate gradients to a residual of
# SCF_NEWTON_RESIDUAL_FRACTION x conv_tol_grad (the next gradient is that
# residual plus O(|x|^2), so one step from 1e-7 reaches a 1e-11 target),
# with at most SCF_NEWTON_MAX_HOPS Hessian products (one response Fock build
# each) per step and SCF_NEWTON_MAX_STEPS steps.
SCF_NEWTON_FINISH_FROM = SCF_ENERGY_GRAD_TOL
SCF_NEWTON_RESIDUAL_FRACTION = 0.1
SCF_NEWTON_MAX_HOPS = 40
SCF_NEWTON_MAX_STEPS = 4
# Ha. Smallest |2 (F_aa - F_ii)| the Newton solve's diagonal preconditioner
# divides by: a near-degenerate pair across the gap is not divided by zero.
SCF_NEWTON_PRECOND_FLOOR = 1e-2

# What a mean field is converged to when it will be differentiated. The
# Lagrangian assumes the occupied-virtual Fock block vanishes, so a loose SCF
# biases the force rather than degrading it gracefully: the force moves by
# |dF| <= 1.2 |g| (|g| = ||2 F_vo||_F; S1 forces of formaldehyde, ethylene
# and acetaldehyde/cc-pVDZ at HF, PBE0 and LRC-wPBEh on ISDF-K), so the
# orbital gradient is what this pair converges. The energy test is made
# non-binding: an energy at |g| is converged to O(|g|^2 / gap), and one ulp
# of a total energy is 2.2e-16 |E|, so |dE| < 1e-14 is met above ~50 Ha only
# by a cycle that repeats the density bit for bit, which on a large system
# need never happen. At 1e-10 the forces sit within 5e-11 Ha/Bohr of the
# 1e-14 runs', their own reproducibility floor between two SCF runs.
SCF_DIFFERENTIABLE_CONV_TOL = SCF_ENERGY_CONV_TOL
SCF_DIFFERENTIABLE_GRAD_TOL = 1e-11
# The energy test of a reference mean field held to the last bits a total
# energy has (one ulp is 2.2e-16 |E|): what the dense reference surfaces and
# the gates that compare against them converge, with SCF_DIFFERENTIABLE_GRAD_TOL
# on the orbital gradient.
SCF_TIGHT_CONV_TOL = 1e-14
# A reference mean field holds its eight-fold ERIs in memory when they fit
# under this fraction of its max_memory, judged from the molecule alone. The
# library's own test also adds what the process already holds, so the same
# molecule moved to screened direct J/K once an earlier calculation left the
# process large, and its energy by ~4e-13. Direct, the reference rebuilds J
# and K in full every cycle: the incremental build moved the forces of water
# cc-pVDZ by 4e-11 Ha/Bohr at the default screening and left some SCFs short
# of 1e-13 in the orbital gradient; the full rebuild sits within 2e-13 of the
# in-memory forces at every screening threshold from 1e-13 to 0.
SCF_INCORE_MEMORY_FRACTION = 0.95

# Overlap-based root following, <Psi(prev)|Psi(now)> from `properties.
# nonadiabatic.follow_state`. Below ROOT_FOLLOW_WEIGHT_MIN the state being
# followed has no counterpart in the displaced manifold: it left the solved
# window, or nroots is too small to hold it. ROOT_FOLLOW_MARGIN_MIN is the gap
# between the best overlap and the runner-up; a small margin is not a small
# weight, since two roots that have mixed share the reference character and
# both overlaps are moderate.
ROOT_FOLLOW_WEIGHT_MIN = 0.5
ROOT_FOLLOW_MARGIN_MIN = 0.2
# The same gap where the anchor decides (`track='anchor'`): the best overlap
# with the state the walk started on minus the runner-up's.
ROOT_ANCHOR_MARGIN_MIN = 0.2
# Where the anchor decides, the root that plainly continues the last committed
# step (step overlap >= ROOT_FOLLOW_WEIGHT_MIN, ahead of the runner-up by
# ROOT_FOLLOW_MARGIN_MIN) is kept in the anchor's band while its overlap with
# the state the walk started on is at least this: the start state is spread
# over a pair of roots, and the walk stays on the adiabatic one it is on
# rather than jumping to the other at the band's edge. Below it the root has
# lost the start state: a jump up to the anchor's root is refused
# (`RootFollowingLost`), a jump down taken. Measured: the walks that jumped at
# the band's edge (BSE-TDA triplet and singlet pairs of a C2v dione and of
# thiophosgene, def2-TZVPP) kept 0.44 to 0.60 of the start state on the root
# they continued; 0.3 lies below that range with room, and keeps a root that
# holds under a tenth of the start state's weight (0.3^2) from passing as it.
ROOT_PAIR_OVERLAP_MIN = 0.3

# What an orbital with no explicitly solved quasiparticle energy carries on the
# BSE diagonal: its mean-field eigenvalue, or that eigenvalue plus the frozen
# shift `GW.qp_states.calibrate_scissor` reads off the explicit roots at the
# reference geometry.
OUTSIDE_TREATMENTS = ('scissor', 'mean-field')

# The adaptive explicit set (`GW.qp_selection`): an analytic-continuation GW at
# the reference geometry selects which admitted orbitals are solved, and the
# rest of the window borrows a solved orbital's shift. Its first-order error
# in each target excitation, B = sum_p |n_p| (|delta_p| + u_p), is held below
# this many meV per target state, well under the ISDF grid's own error.
ADAPTIVE_QP_TOL_MEV = 1.0
# The fraction of that budget the selection aims for before the explicit roots
# exist, so that the check on the production eigenvectors rarely has to add a
# state (each addition costs a second Casida at the reference geometry).
ADAPTIVE_SELECT_MARGIN = 0.5
# Largest residual AC minus explicit shift on the frontier pair, eV, above
# which the continuation is unfit to select and the whole window is solved.
ADAPTIVE_AC_CALIBRATION_MAX_EV = 0.1
# Largest |AC shift| the continuation is trusted to judge, eV; beyond it the
# state is solved explicitly. Explicit shifts seen on HF and range-separated
# references stay below 1.6 eV.
ADAPTIVE_AC_SHIFT_MAX_EV = 3.0
# Roots within this many eV of a target, on the selection spectrum, become
# targets too: along a walk they can mix with or swap onto the followed state.
ADAPTIVE_ROOT_MIX_EV = 0.1
# Largest |delta_p| + u_p of a hole, eV, whatever its weight in the targets: a
# hole further from its own root than this is solved. A single excitation has
# sum_p |n_p| ~ 2, so every root, targeted or not, then sits within twice this
# of its whole-window energy, i.e. within ADAPTIVE_ROOT_MIX_EV: a root too far
# from a target at R0 to be one cannot be pushed onto it by the scissors.
ADAPTIVE_HOLE_MAX_EV = 0.5 * ADAPTIVE_ROOT_MIX_EV
# Rounds of additions after the reference-geometry check on the production
# eigenvectors before the whole window is solved instead.
ADAPTIVE_MAX_ROUNDS = 2

# Single-pole energy Omega_p (eV) of a solvent's electronic response. Duchemin,
# Amblard and Blase, J. Chem. Theory Comput. 20, 9072 (2024) write
# eps_opt(w)^-1 = 1 + (eps_inf^-1 - 1) f(w; Omega_p) and show that the spatial
# and frequency degrees of freedom of the reaction field then decouple, so
# v_reac(w) = v_reac(0) f(w; Omega_p); on the imaginary axis f continues to
# g(iu) = Omega_p^2 / (u^2 + Omega_p^2), a scalar that damps vtilde above the
# solvent's own plasmon.
#
# 'fit' is a fit to the measured visible-UV response, 'f_sum' the value that
# makes the model's high-frequency tail match the f-sum rule -omega_p^2/u^2
# with omega_p = sqrt(4 pi n_e) the valence plasma frequency, Omega_p =
# omega_p / sqrt(1 - 1/eps_inf).
SOLVENT_PLASMON_EV = {
    'water':            {'fit': 21.0, 'f_sum': 32.5},
    'toluene':          {'fit': None, 'f_sum': 26.6},
    'carbon disulfide': {'fit': None, 'f_sum': 29.0},
    'dichloromethane':  {'fit': None, 'f_sum': 32.8},
}

# ---------------------------------------------------------------------------
# src/properties/: everything computed from a potential-energy surface
# ---------------------------------------------------------------------------

# Reciprocal centimetres per Hartree, for a vibrational frequency.
HARTREE_TO_CM = 219474.6313702          # CODATA 2014
# Electron masses per unified atomic mass unit: a chemist's mass into the
# atomic units a Hessian is expressed in.
AMU_TO_ME = 1822.888486209               # CODATA 2018

# Boltzmann constant in Hartree per Kelvin: k_B T of a rate expression, in the
# same energy unit as every gap and reorganization energy it is compared with.
BOLTZMANN_HARTREE_PER_KELVIN = 3.166811563e-6
# The atomic unit of time in seconds; a rate in inverse atomic time becomes s^-1
# by dividing by it.
ATOMIC_TIME_SECONDS = 2.4188843265857e-17
# The speed of light in atomic units, 1/alpha. It enters spontaneous emission
# as c^-3, so a rate is cubic in this number and quoting it to three digits is
# a 0.1% error in every radiative lifetime.
SPEED_OF_LIGHT_AU = 137.035999177        # CODATA 2022

# hc in Hartree nm: a photon of E Hartree has the vacuum wavelength
# HARTREE_WAVELENGTH_NM / E nm (lambda = 2 pi c / E in Bohr).
HARTREE_WAVELENGTH_NM = 2.0 * math.pi * SPEED_OF_LIGHT_AU * BOHR_TO_ANGSTROM / 10.0
# Avogadro's number, exact in the 2019 SI.
AVOGADRO = 6.02214076e23
# A molar absorption coefficient in M^-1 cm^-1 per absorption cross section in
# Bohr^2: eps = sigma N_A / (1000 cm^3 L^-1 ln 10), the decadic convention of
# a measured spectrum.
MOLAR_ABSORPTION_PER_BOHR2 = ((BOHR_TO_ANGSTROM * 1e-8) ** 2 * AVOGADRO
                              / (1000.0 * math.log(10.0)))
# The integrated infrared absorption coefficient N_A pi |d mu / dq|^2 / (3 c^2)
# in km/mol, |d mu / dq|^2 in e^2 / m_e.
INFRARED_KM_PER_MOL = (AVOGADRO * math.pi * BOHR_TO_ANGSTROM * 1e-13
                       / (3.0 * SPEED_OF_LIGHT_AU ** 2))
# The dipole strength (e a_0)^2 in 1e-40 esu^2 cm^2, and the rotational strength
# (e a_0)(e hbar / m_e c) = alpha (e a_0)^2 in 1e-44 esu^2 cm^2, the units of
# vibrational circular dichroism.
DIPOLE_STRENGTH_CGS = 2.541746473 ** 2 * 1e4          # CODATA 2018, Debye^2
ROTATIONAL_STRENGTH_CGS = DIPOLE_STRENGTH_CGS * 1e4 / SPEED_OF_LIGHT_AU
# Grid points per standard deviation of the narrowest band in a Förster
# overlap integral (`photophysics.forster`): by default, and the fewest a
# supplied grid may have. The overlap interpolates the convolution of two
# bands, at least as wide as either, by a cubic spline between grid points;
# for a Gaussian of width sigma its error is about (5/384) 3 (h/sigma)^4 of
# the peak: 2e-7 at 20 points, 1e-5 at 8.
FORSTER_POINTS_PER_WIDTH = 20
FORSTER_MIN_POINTS_PER_WIDTH = 8
# A photon-energy grid built from a vibronic model's cumulants
# (`band_shape.vibronic_band_grid`) reaches BAND_GRID_WIDTHS standard
# deviations (plus the Lorentzian FWHM) beyond each band's mean and resolves the
# narrowest width by BAND_GRID_POINTS_PER_WIDTH points. A rate integral reaches
# RATE_BAND_GRID_WIDTHS: its E^3 (radiative) or overlap weight puts weight in a
# tail that BAND_GRID_WIDTHS leaves short by a few 1e-7 of the rate.
BAND_GRID_WIDTHS = 8.0
BAND_GRID_POINTS_PER_WIDTH = 20
RATE_BAND_GRID_WIDTHS = 12.0
# FWHM of a Gaussian per standard deviation, 2 sqrt(2 ln 2).
GAUSSIAN_FWHM_PER_SIGMA = math.sqrt(8.0 * math.log(2.0))
# Exponent F below which a Franck-Condon density e^F times its bell integral is
# zero in double precision: ln of the smallest normal float (-708) less a
# margin of e^40 for a bell prefactor 1/sqrt(2 pi F''), which only a band
# narrower than 1e-17 Hartree could exceed.
FC_UNDERFLOW_EXPONENT = -748.0
# The real-time Franck-Condon integrals (src/properties/franck_condon.py,
# duschinsky.py): points per period of the fastest phase, the first window in
# widths of the band (t_decay over its standard deviation), and the cap on a
# grid's points (`FCTimeGrid`); the fraction of its largest |G| below which
# the integrand at a window's ends counts as decayed; the windows tried, each
# twice the last; and the fewest points of a grid over [-t_max, t_max].
FC_DT_PER_PERIOD = 24
FC_T_DECAY = 9.0
FC_MAX_POINTS = 1 << 20
FC_DECAYED_FRACTION = 1e-10
FC_WINDOWS = 13
FC_MIN_POINTS = 33

# Largest |H_ixjy - H_jyix| a finite-difference Hessian (src/properties/
# hessian.py) may carry before it is refused, relative to its own largest
# element. The two halves of a central difference of an exact force differ by
# the force noise over h plus the O(h^2) truncation, so a large value means
# the step is outside the surface's Taylor radius or the forces are noisy.
# Formaldehyde/cc-pVDZ/B3LYP at NUCLEAR_FD_STEP: 4.0e-07 density-fitted,
# 7.6e-02 on the 148-point interpolation grid.
HESSIAN_FD_ASYMMETRY_TOL = 1e-3

# Relative asymmetry below which a finite-difference Hessian is at its force
# noise floor and its step scaling is not tested: an ISDF force reproduces to
# ~1e-8 Ha/Bohr, which over h = 1e-3 is ~1e-5 of a force constant.
HESSIAN_FD_NOISE_REL = 1e-5

# Range the asymmetry ratio between steps 2h and h must fall in above the
# noise floor: h^2 truncation gives 4 (3.85 on formaldehyde's G3 ISDF grid). A
# surface still rough on the step's scale gives less (2.38 on a coarser grid of
# the same molecule).
HESSIAN_FD_STEP_RATIO = (2.5, 6.0)

# Level of ISDF_GRID_ACCURACY ('GH', see there) a finite-difference Hessian of
# an ISDF-K mean field is built on. The ISDF energy depends on the orientation of each
# atom's interpolation cloud (1e-5 to 1e-4 Ha within a few degrees on
# formaldehyde), and the covariant atomic frames turn the clouds at 1-20 rad
# per Bohr of nuclear motion, so on coarse grids the surface is rough on a
# 1e-3 Bohr scale and its force constants are wrong even in the h -> 0 limit
# although the force is exact. Formaldehyde/cc-pVDZ/B3LYP against density
# fitting, largest frequency error: 1362 cm^-1 at 148 points per atom, 405 at
# the (16, 10, 6, 2) grid, 24 at (24, 15, 9, 3), 11 at (32, 20, 12, 4); on
# Hartree-Fock 93 at (24, 15, 9, 3) and 35 at (32, 20, 12, 4).
ISDF_HESSIAN_MIN_GRID = 'GH'

# Minimum share of sum (X+Y)^2 in a BSE root's winning Gamma_i (x) Gamma_a
# channel for the root's point-group irrep label (src/properties/
# characters.py) to be trusted. Below this the transition amplitude is spread
# over more than one symmetry channel -- by a distorted geometry, or by an SCF
# that converged to a symmetry-broken solution -- and the label is not
# meaningful.
PURITY_FLOOR = 0.99

# Orbitals of one mean field closer than this (Ha) form one block that
# `characters.symmetry_labels` rotates into irrep-pure orbitals before it labels
# the roots: an SCF run without symmetry returns any rotation within a
# degenerate pair (the B2u/B3u halves of a linear molecule's pi), and the
# amplitudes are rotated with it. Rotating a block of orbitals that are already
# pure changes nothing, so the window may hold accidental near-degeneracies.
SYMMETRY_BLOCK_TOL = 1e-4
# A root in such a block whose transition amplitude lies in one symmetry
# channel up to ROOT_CHANNEL_IMPURITY_MAX of its weight is pure already and is
# not rotated: only roots a solver returned mixed within a degeneracy are.
ROOT_CHANNEL_IMPURITY_MAX = 1e-8

# Quasiparticle-orbital character (`properties.characters`). The window of
# canonical orbitals Pipek-Mezey localizes, on the orbital's own side of the
# gap and starting at the frontier; a localized orbital whose largest fragment
# population is below the floor is reported as not cleanly assigned.
CHARACTER_WINDOW = 6
LOCALIZED_ASSIGNMENT_FLOOR = 0.8

# Fragment localization (`fragments.localization`): the Pipek-Mezey
# functional tolerance. Tighter than pyscf's 1e-6 default because the local
# orbitals are differentiated -- a finite difference of a diabatic element
# over h = 1e-3 Bohr needs the localization converged well past h^2.
FRAGMENT_PM_CONV_TOL = 1e-12
FRAGMENT_PM_CONV_TOL_GRAD = 1e-9
FRAGMENT_PM_POLISH_MAX = 2000
# pyscf's Pipek-Mezey solve takes at most FRAGMENT_PM_MAX_CYCLE cycles; the
# Newton polish after it at most FRAGMENT_PM_POLISH_STEPS steps, each a dense
# least squares (singular values below FRAGMENT_PM_POLISH_RCOND of the largest
# cut) up to FRAGMENT_PM_POLISH_MAX rotation parameters, else a MINRES solve
# to FRAGMENT_PM_POLISH_MINRES_RTOL in FRAGMENT_PM_POLISH_MINRES_MAX_ITER steps.
FRAGMENT_PM_MAX_CYCLE = 500
FRAGMENT_PM_POLISH_STEPS = 8
FRAGMENT_PM_POLISH_RCOND = 1e-12
FRAGMENT_PM_POLISH_MINRES_RTOL = 1e-6
FRAGMENT_PM_POLISH_MINRES_MAX_ITER = 500

# The fragment partition (`src.fragments.partition`). Up to
# FRAGMENT_DENSE_MAX rows every block is diagonalized and every resolvent
# solved densely; above it, by Davidson and conjugate gradients to
# FRAGMENT_SOLVE_TOL. The pole guard asks Omega_0 to sit FRAGMENT_POLE_MARGIN
# Hartree (0.27 eV) below the lowest eigenvalue of A_QQ, so Sigma(Omega) is
# smooth over the diabats' range.
FRAGMENT_DENSE_MAX = 3000
# The same limit for a matrix-free (ISDF) operator: forming a block there
# costs one whole-system action per row, against the few hundred an
# iterative solve takes.
FRAGMENT_MATRIX_FREE_DENSE_MAX = 256
FRAGMENT_SOLVE_TOL = 1e-10
FRAGMENT_POLE_MARGIN = 0.01
# A partition checkpoint (`fragments.checkpoint`) is reused only
# when its fingerprint arrays agree with the new build's to this much, relative
# to the larger of 1 and the array's largest entry: at the solvers' own
# tolerance, far below what a 5e-4 Bohr step or another orbital choice moves.
FRAGMENT_CHECKPOINT_MATCH_TOL = 1e-10
# The fingerprint's probe (`fragments.checkpoint`): the seed of its random
# vectors, the rows of the operator's action it keeps and the columns of the
# random block the operator acts on. Any seed: a probe only has to be the same
# in the run that saves and the run that reads.
FRAGMENT_CHECKPOINT_PROBE_SEED = 1
FRAGMENT_CHECKPOINT_PROBE_ROWS = 4096
FRAGMENT_CHECKPOINT_PROBE_COLUMNS = 2

# Finite-difference diabats (`tests/fragment_diabatic_fd.py`): a displaced diabat that
# overlaps its reference by less than this has mixed within its block, and its
# difference would follow a different state.
DIABAT_OVERLAP_FLOOR = 0.9

# Analytic diabatic gradients (`gradients.fragment_diabatic`): a diabat whose
# block holds another state closer than this (Hartree) has no well-defined
# eigenvector response, which divides by the gap.
DIABAT_GAP_MIN = 1e-4
# The localization response of a diabatic gradient
# (`gradients.fragment_diabatic`): MINRES over the rotations between fragments
# (FRAGMENT_LOCALIZATION_MINRES_MAX_ITER steps), accepted when its full
# residual is within FRAGMENT_DECOUPLING_RESIDUAL_FACTOR of the tolerance (the
# inside-fragment rotations decouple to that), else MINRES on the full system
# (FRAGMENT_LOCALIZATION_FULL_MAX_ITER steps); a last iterate whose residual is
# within FRAGMENT_RESPONSE_ACCEPT_FACTOR of the tolerance counts as converged.
# The diabat response's MINRES takes FRAGMENT_RESPONSE_MINRES_MAX_ITER steps
# and the same acceptance factor.
FRAGMENT_LOCALIZATION_MINRES_MAX_ITER = 5000
FRAGMENT_LOCALIZATION_FULL_MAX_ITER = 20000
FRAGMENT_DECOUPLING_RESIDUAL_FACTOR = 10.0
FRAGMENT_RESPONSE_ACCEPT_FACTOR = 1e3
FRAGMENT_RESPONSE_MINRES_MAX_ITER = 5000
# Hartree. The smallest magnitude the diagonal preconditioner of the diabat
# response's MINRES may take (`gradients.fragment_diabatic`).
DIABAT_RESPONSE_PRECONDITIONER_FLOOR = 1e-2
# Hartree. A root gradient's partition must have been built at the root: the
# A_eff eigenvalue nearest the guess and Omega_0 agree to this.
FRAGMENT_ROOT_MATCH_TOL = 1e-8
# Columns per folded ADC(2) product when a fragment operator's K(Omega_0) is
# formed whole (`gradients.adc.fragment_adc2`).
ADC2_FRAGMENT_DENSE_BLOCK = 64
# Eigenvalues of the ADC(2) fragment pair matrix sum_k w_k sym(s_k t_k^T) below
# this fraction of its largest carry no weight (`ADC2Response.pair_force`): the
# pair vectors' span holds the rest exactly.
ADC2_FRAGMENT_PAIR_RANK_CUT = 1e-14
# Gigabytes of three-index factors the triplet-pair coupling
# (`fragments.tta_coupling`) holds at once while it streams the fitted
# integrals over the auxiliary index.
TTA_DF_BLOCK_GB = 2.0
# Roots carried beyond those asked for in the full-BSE block Davidson of the
# fragment partition (`davidson.run_davidson`'s extra_roots): with only the
# quasiparticle diagonal as preconditioner, a root just above the last one
# asked for otherwise leaves the subspace at each restart.
FRAGMENT_DAVIDSON_EXTRA_ROOTS = 4
# Hartree. The smallest magnitude the diagonal preconditioner of the
# partition's resolvent solve may take: no correction is divided by a number
# closer to zero.
FRAGMENT_PRECONDITIONER_FLOOR = 1e-3
# Newton step (Hartree) at which the pole guard stops locating the lowest
# positive eigenvalue on Q. It sharpens the reported value only, not the
# guard's verdict.
FRAGMENT_GUARD_NEWTON_TOL = 1e-6
# Residual norm and cycle budget of the pole guard's Davidson on Q. The guard
# decides a sign against FRAGMENT_POLE_MARGIN, and a Ritz value's error goes
# as |r|^2 over the gap to the next eigenvalue, so 1e-5 decides it with
# orders of magnitude to spare. Q holds every pair but the diabats' and a dense
# cluster of states at its low end, where one root converges slowly.
FRAGMENT_GUARD_TOL = 1e-5
FRAGMENT_GUARD_MAX_CYCLE = 1000
# Seed of the two generic AO vectors a, b that fix each diabat's sign: the
# sign of a^T T b, T its AO transition density (`partition.diabat_phase`).
# Any integer: it fixes a convention, and |couplings| do not depend on it.
FRAGMENT_PHASE_SEED = 1

# How many orbitals past the frontier are solved to find the lowest-energy
# attachment or removal: G0W0 reorders states relative to the mean field, so
# the quasiparticle LUMO is not always the first virtual, but it is never far.
QP_ORDER_SEARCH = 4

# Eq. (18) arrays kept per mean field (`reaction_field`): callers alternate
# between the optical response and its static partner, per spin layout.
REACTION_FIELD_CACHE_SIZE = 4

# Above this nuclear charge a scalar-relativistic reference stops being
# optional: the X2C spin-orbit operator and a non-relativistic mean field are
# then in visibly different pictures. Krypton, i.e. anything past the 3d row,
# which is where every phosphorescent emitter sits.
HEAVY_ATOM_Z = 36
# Assembling the singlet-triplet blocks of the effective relativistic
# Hamiltonian inconsistently shows up as non-Hermiticity, so it is refused
# rather than symmetrised away; the blocks are sums of a handful of
# contractions and land far inside this.
QDPT_HERMITICITY_TOL = 1e-12
# Davidson residual for a spin-orbit manifold. Looser than the gradient
# chains' because a coupling is a contraction over the whole vector rather
# than a single eigenvalue, and averages its residual down.
SOC_MANIFOLD_CONV_TOL = 1e-5

# Cartesian geometry optimizer, Hartree/Bohr and Bohr; all four must hold.
# `opt_grad_max` is the largest force component at the converged geometry, the
# residual the convergence test is applied to. The name is not `grad_max`
# because that word also means the driving force at a fixed input geometry, a
# different number about a different geometry.
GEOM_OPT_CONV = {'opt_grad_max': 4.5e-4, 'grad_rms': 3.0e-4,
                 'step_max': 1.8e-3, 'step_rms': 1.2e-3}

# Bohr. geomeTRIC carries a geometry in Angstrom through its own Bohr radius
# (CODATA 2018, 3.2e-11 relative from BOHR_TO_ANGSTROM), so the start it
# hands back is the given one displaced by ~1e-10 Bohr. A requested geometry
# within this of the walk's start is the start, evaluated at its own bits,
# which is what lets a surface's first point (`FirstPoint`) answer it.
GEOMETRIC_START_TOL = 1e-8

# The body frame (`body_frame.BodyFrame`): a frozen convention that carries a
# direction turns with the Kabsch rotation of the geometry onto the one it was
# frozen at. That rotation is undetermined where the atoms lie on a line: a
# geometry whose superposition Sylvester denominators fall below this fraction
# of the largest has no rotation derivative, nor has an axis rotation where the
# leading spread gap closes to this fraction.
BODY_FRAME_MIN_SPREAD = 1e-6

# A reference whose second principal spread is at most this fraction of its
# first is linear for the body frame and its conventions: every atom's cloud
# sits on its principal-axis frame, the pivots are closed under the C4
# rotations about the axis the clouds carry, and the frame is the axis rotation
# with a twist read modulo 90 degrees (`body_frame.BodyFrame`). Kabsch has no
# denominators near such a reference a step away, where the walk turns the bend
# plane (about s1_ref s1_here cos(turn)); 0.1 is a bend of about 6 degrees,
# and every non-linear benchmark input lies above 0.24 (cyanogen cc-pVDZ).
BODY_FRAME_LINEAR_BEND = 0.1

# A reference bent by at least this fraction of its length is turned by Kabsch
# alone, as without the axial frame (bit for bit); between BODY_FRAME_LINEAR_BEND and this
# the frame blends a winding twist frame into Kabsch (polar factor of the
# weighted sum, a smoothstep in the reference's bend).
BODY_FRAME_KABSCH_BEND = 0.2

# The twist of a linear reference's frame is read as theta = arg(Gamma^2
# conj(gamma_0)^2 + Gamma0^2) / 4, Gamma0 = (g s0)^2 with g this value: Gamma =
# sum_i beta_i^2 is about (bend s0)^2, so theta fades to 0 about the line below
# a bend of about g and every jump of the branch is exactly 90 degrees (unseen
# by the C4-closed clouds). The twist left untracked, a share of about
# Gamma0^2 / |Gamma|^2, costs the clouds at most 2e-12 Ha at a bend of g on
# cyanogen cc-pVDZ (the cost grows as the bend to the fourth power: 2e-8 Ha at
# 1e-2); smaller g costs nothing on a G1 fit (FD and covariance at the
# fit's floor at 1e-3).
BODY_FRAME_TWIST_GAMMA0 = 1.0e-3

# The same weight for the winding twist of the blend band, Z = sum_i a_i . x_i
# + i u . sum_i a_i x x_i against the reference's perpendicular parts a_i:
# Z0 = (z s0)^2 with z this value. Smaller than GAMMA0 because Z is a product
# of two bends and can be small when the bend pattern changes (cyanogen's
# Sigma_u excited-state walk: 1 - w = 5e-3 at (2e-3 s0)^2, 2e-5 at (5e-4 s0)^2).
BODY_FRAME_TWIST_Z0 = 5e-4
# A blended frame warns (BodyFrameNearDegenerate) where its twist reading |Z|
# falls below this many Z0: there the force through the twist adjoint is
# bounded only by max|a_perp| / (2 Z0) times dE/dtwist (4-8 Ha/Bohr at |Z|
# ~ Z0 on cyanogen cc-pVDZ).
BODY_FRAME_NEAR_DEGENERATE = 10.0

# The refreeze of both optimizers, an outer loop around the walk. After a walk
# converges at R*, its frozen conventions are rebuilt there -- the ones this
# geometry would choose -- and the drift E_new(R*) - E_old(R*) is measured at
# that one geometry (the rebuilt surface's first evaluation against the old
# surface's last), so it holds the change of the conventions and none of the
# walk's descent. The state is relaxed on the rebuilt surface; a drift above
# REFREEZE_TOL_MEV refreezes again at that walk's minimum, at most
# REFREEZE_MAX_PASSES times, and a drift still above it is warned about and
# flagged (`optimize.RefreezeNotConverged`). A few meV is far below the accuracy of GW-BSE
# excitation energies and gaps.
REFREEZE_TOL_MEV = 3.0
REFREEZE_MAX_PASSES = 4

# Ha. A walk resumed on a surface part of which its record did not keep
# (`photophysics.stages.Run.scheme_b_restored`) is evaluated once at its last
# accepted geometry: an energy further than this from the recorded one is
# warned about and flagged. geomeTRIC's own energy criterion; a solvent loop
# tied to the gradient leaves about 1e-7 (LOOP_TIED_Q_FLOOR).
RESUMED_ENERGY_TOL = 1e-6

# The start of every excited-state walk (`optimize.start_nudge`). A surface
# invariant to rigid motion keeps the point group of the geometry a walk
# starts at, so a walk from a symmetric geometry stops at the symmetric
# stationary point even where it is a saddle. The start is moved by a fixed
# random internal displacement (rigid motion projected out), scaled so that
# its largest atomic displacement is START_NUDGE_BOHR: a tenth of the first
# trust radius, worth ~1e-4 Ha on a stiff mode, and above what a walk
# converges to (GEOM_OPT_CONV's step_max 1.8e-3 Bohr). START_NUDGE_SEED makes
# it the same vector at every launch for a given geometry.
START_NUDGE_BOHR = 0.02
START_NUDGE_SEED = 1729

# A walk held in its start's point group (`Base.geometry.point_group`) detects
# the group at HOLD_POINT_GROUP_TOL_BOHR: pyscf's own detection tolerance
# (1e-5 Bohr), ten times looser, so a start written to five decimals in
# Angstrom is still found in its group and then symmetrized onto it exactly.
HOLD_POINT_GROUP_TOL_BOHR = 1e-4
# `point_group.transition_characters` evaluates a transition density on CHARACTER_SAMPLES_PER_ATOM points per atom,
# drawn from a Gaussian cloud of spread CHARACTER_SAMPLE_SPREAD_BOHR around each atom by a generator seeded with
# CHARACTER_SAMPLE_SEED, so the same molecule is sampled on the same points.
CHARACTER_SAMPLES_PER_ATOM = 64
CHARACTER_SAMPLE_SPREAD_BOHR = 1.5
CHARACTER_SAMPLE_SEED = 1
# A followed root in a held walk is of one irrep when every character of its
# transition density under the held operations has |chi| at least
# HOLD_IRREP_PURITY_MIN: 1 at a symmetric geometry up to rounding, so 0.9
# only tolerates a geometry the projection holds to 1e-10 Bohr; a root below
# it has left the walk's irrep (or mixed out of it).
HOLD_IRREP_PURITY_MIN = 0.9

# Conformer search over the soft torsions of a twisted emitter.
# A bond is drawn when the internuclear distance is within this factor of the
# sum of the two covalent radii.
CONFORMER_BOND_SCALE = 1.25
# ... and it counts as single, hence torsionally soft, only above this fraction
# of the same sum, which stands in for a bond order the connectivity does not
# carry. A C=C at 1.33 A is 0.88 of 2 r_C and an amide C-N at 1.33 A is 0.92 of
# r_C + r_N, while a C-C single bond at 1.53 A is 1.01 and butadiene's central
# bond at 1.47 A is 0.97, so the cut separates the rotatable bonds from the
# rigid ones. Conjugation that shortens a formally single bond below it is read
# as rigid, which is the conservative error: a torsion is missed, never invented.
CONFORMER_SINGLE_BOND_RATIO = 0.93
# Torsion values enumerated per rotatable bond, as offsets from the input
# geometry; 3 is the anti/gauche+/gauche- pattern of an sp3-sp3 bond.
CONFORMER_TORSION_GRID = 3
# Starts the enumeration is truncated to. The product is
# CONFORMER_TORSION_GRID ** n_torsions, so this and not the grid size is what
# bounds the cost: five soft torsions on a donor-acceptor emitter is already
# 243 relaxations, each a full excited-state optimization.
CONFORMER_MAX_STARTS = 64
# Two relaxed structures are one conformer when they agree in energy to this
# (Hartree) and in superposed heavy-atom RMSD to this (Angstrom). 1e-4 Ha is
# 2.7 meV, a tenth of k_B T at room temperature and far below any gap that
# changes a population; 0.15 A sits above the geometric residual of a loose
# relaxation and below the 0.5-1 A that separates a gauche minimum from an anti
# one.
CONFORMER_ENERGY_TOL = 1e-4
CONFORMER_RMSD_TOL = 0.15
# Graph automorphisms enumerated to make that RMSD symmetry-aware. Permuting
# equivalent atoms is what stops the two ends of a symmetric molecule from
# being reported as two conformers; the cap keeps a highly symmetric skeleton
# from enumerating a combinatorial group.
CONFORMER_MAX_AUTOMORPHISMS = 64
# Screening relaxation: GEOM_OPT_CONV loosened by this factor. The pass only has
# to identify which torsional basin a start fell into, and the survivors are
# relaxed again at full convergence, so a threshold an order of magnitude looser
# locates the basin at a fraction of the cycles.
CONFORMER_SCREEN_LOOSENING = 10.0
CONFORMER_SCREEN_CONV = {k: CONFORMER_SCREEN_LOOSENING * v
                         for k, v in GEOM_OPT_CONV.items()}
# Temperature (Kelvin) the conformer populations are reported at.
CONFORMER_TEMPERATURE = 300.0
# Weisfeiler-Lehman refinement rounds behind the symmetry-aware RMSD. Three
# rounds separate atoms that differ within three bonds, which is what tells a
# CH2 from a CH3 and one ring substitution pattern from another; more rounds
# only ever split classes further, so a missed automorphism costs a duplicate
# conformer and never a wrong merge.
COLOUR_REFINEMENT_ROUNDS = 3
# Torsion change between a ground-state conformer and the excited minimum it
# relaxes to, degrees, above which the pair is a twisted-ICT pair: a
# carbazole-triazine dihedral goes from 50-60 in S0 towards 90 in a TICT
# state, and a planar-to-twisted switch moves by more.
CONFORMER_TWIST_TOL = 25.0
# Geometric tolerance (Bohr) of the point-group detection behind the
# rotational symmetry number: a relaxed minimum is symmetric to the
# optimizer's residual, a few 1e-3 Bohr, not to pyscf's default 1e-5.
CONFORMER_SYMMETRY_TOL = 0.05
# A molecule whose smallest principal moment of inertia is below this fraction
# of its largest is treated as linear by `conformer_weights.log_moments`, whose
# rotational term is then ln I of the two equal moments.
CONFORMER_LINEAR_INERTIA_RATIO = 1e-6

# Ring and inversion conformer starts (`properties.ring_conformers`).
# Total puckering amplitude Q of a start, Angstrom: cyclohexane's chair has
# 0.63, cyclopentane 0.43, a dihydroacridine's fold ~0.3.
RING_PUCKER_AMPLITUDE = 0.5
# Phases (degrees) of the starts of every puckering mode m < N/2. Off the
# symmetric values on purpose: a boat (phase 0 of a six-ring) is a saddle
# between two twist-boats, and a start exactly on it keeps its C2v symmetry
# all the way down (cyclohexane HF/STO-3G: the boat start stays a boat, 0.30
# eV up, the 15-degree one reaches the twist-boat, 0.26 eV up).
RING_PUCKER_PHASES = (15.0, 75.0)
# Rings of these sizes are searched; larger rings are macrocycles, whose
# conformers no single puckering mode describes.
RING_SIZES = (4, 5, 6, 7, 8)
# Height of a three-coordinate centre above the plane of its neighbours,
# Angstrom, below which it counts as planar and has no inversion: ammonia
# stands 0.38 out of its plane, trimethylamine 0.45, an amide nitrogen < 0.1.
INVERSION_MIN_HEIGHT = 0.15
# A ring bond counts as single (the ring can pucker about it) above this
# fraction of the summed covalent radii (pyscf's table, C 0.73 A): benzene's
# C-C is 0.95, pyridine's C-N 0.93, pyrrole's 0.95, thiophene's C-S 0.96 and
# carbazole's C-N 0.965, against 1.05 for a C-C single bond, 1.03 for an
# ether C-O and 0.98-0.99 for phenoxazine's C-O and C-N (a furan's 0.98
# passes too and costs two starts that relax back to planar).
RING_SINGLE_BOND_RATIO = 0.97

# Restrained torsion scans (`properties.torsion_scan`).
# Force constant of the torsional restraint of a scan point, Hartree/rad^2:
# 2 Hartree/rad^2 holds a dihedral whose surface pulls with 1 kcal/mol/deg
# (0.091 Ha/rad) to within 3 degrees; a scan point reports its residual.
TORSION_RESTRAINT_K = 2.0
# Halvings of one scan increment before the scan stops.
SCAN_MAX_HALVINGS = 3

# The ISDF interpolation grid `gradients.gwbse.surface_factory.potential_energy_surface`
# asks for when the caller names none: the level of ISDF_GRID_ACCURACY
# validated to 4 meV on the three lowest BSE roots. A basis or an element with
# no row at it is refused there rather than dropped to a coarser default,
# which is a different factorization and not a coarser one.
SURFACE_GRID_ACCURACY = 'G2'

# eV in meV, for a difference already taken in eV.
EV_TO_MEV = 1000.0

# Hartree in meV. Derived from HARTREE_TO_EV rather than spelled again, so the
# refreeze drift a relaxation record reports in meV and the excitation energy
# it reports in eV can never be two different conversions.
HARTREE_TO_MEV = EV_TO_MEV * HARTREE_TO_EV

# The saddle test of a minimum's Hessian (`optimize.escape_saddle`). A walk's
# end is a saddle when the lowest curvature of the internal Cartesian Hessian
# (rigid motion projected out, Ha/Bohr^2) is below SADDLE_CURVATURE_TOL; it is
# then left along that mode by SADDLE_ESCAPE_STEP_BOHR (the first trust radius
# of `optimize`) and walked again. The tolerance is the curvature whose
# energy gain over that step, |k| s^2 / 2, is SADDLE_ENERGY_TOL_MEV: a softer
# negative mode lowers the energy by less than 0.1 meV over the escape step,
# far inside the refreeze tolerance. It sits five times above the noise of a
# central-difference Hessian of the excited-state force at NUCLEAR_FD_STEP
# (asymmetry 1.5e-4 Ha/Bohr^2 at the formaldehyde S1 minimum, LRC-wPBEh/
# cc-pVDZ, ISDF-K mean field converged to SCF_OPTIMIZATION_GRAD_TOL).
SADDLE_ESCAPE_STEP_BOHR = 0.1
SADDLE_ENERGY_TOL_MEV = 0.1
SADDLE_CURVATURE_TOL = (-2.0 * SADDLE_ENERGY_TOL_MEV / HARTREE_TO_MEV
                        / SADDLE_ESCAPE_STEP_BOHR ** 2)

# Seconds `properties.excitations` waits for git to name the commit a record
# was produced on. Provenance is not worth blocking a calculation for: the
# stamp falls back to 'unknown' when the call does not return in time.
GIT_PROVENANCE_TIMEOUT = 10.0


# BLAS threads at or above which a pyscf-OpenMP kernel is worth running with
# the BLAS pool held at one thread (`Base.utils.parallel.threads.blas_single_threaded`).
# The two pools spin against each other, and the cost of that contention is
# what the wrap removes. It grows with the threads there are to contend over,
# so on two or three threads there is nothing to win and the entry cost of
# the wrap is all that is left -- which is what this gates.
BLAS_WRAP_MIN_THREADS = 4
# Bytes of stack each simulated rank's thread (`simulated_comm.run_simulated`)
# runs on. A thread otherwise gets the C library's default, which glibc sets
# to 2 MiB when the process's stack limit is unlimited, while the threaded LU
# behind numpy.linalg.solve in OpenBLAS puts about half a megabyte on the
# stack per recursion level: a large solve that runs on the main thread
# overflows the guard page of a 2 MiB rank thread and the process dies in
# SIGSEGV, with no Python traceback.
RANK_THREAD_STACK = 64 * 2**20
# Threads the einsum's operand copies run on at most (`threaded_copies`): more copy
# threads than this gain nothing over it.
THREADED_COPY_MAX_THREADS = 32


# Fraction of the job allocation's memory that `Base.utils.parallel.memory.
# allocation_max_memory_mb` hands to pyscf's own `max_memory`. pyscf's buffers
# (the DF tensor, the numint grid) are not the whole process: mo_coeff, the
# ISDF factors and python's own overhead can run close to as large as the
# capped buffers do. Handing pyscf the whole allocation would leave that other
# half nowhere to go and the job would be killed for memory it never asked
# pyscf for; 0.6 leaves it 40% of the allocation.
ALLOCATION_MEMORY_FRACTION = 0.6


# Pseudo-inverse cutoff of the minimax transform fits
# (`Base.utils.grids.time_frequency.minimax_transform_weights`), relative to the
# largest singular value of that row's design matrix. The fit is a per-point
# least squares solved through an SVD, and below `_REGULARIZATION_ABOVE` points
# it carries no Tikhonov term, so the filter is 1/S: an exactly zero singular
# value gives 0/0 and one below 1.5e-162 squares to zero and gives an
# infinity, either filling a row of the transform with non-numbers that
# propagate into W(i.tau) and the self-energy. Both occur: a minimax tau point
# large enough that exp(-x tau) underflows over the whole node range leaves an
# exactly zero column in the design matrix. The cutoff separates
# arithmetically zero from small: the smallest relative singular value any
# grid here reaches is 2e-17, and GreenX inverts those deliberately
# (conditioning is the regularization's business), so it drops only what the
# arithmetic cannot invert.
TRANSFORM_FIT_RCOND = 1e-100


# Lebedev order of the cavity surface: 11 is 50 points per sphere against
# pyscf's own default of 29, which is 302. The continuum's cost is the surface
# potential of the density, n_ao^2 x n_surf, so this is the only knob that
# moves it, and refining it buys almost nothing: formaldehyde's solvation
# energy in toluene moves 0.4 meV between orders 11 and 29, and biphenyl's
# relaxed inter-ring torsion agrees at orders 11 and 17 to a hundredth of a
# degree.
PCM_LEBEDEV_ORDER = 11

# COSMO-optimized atomic radii in Angstrom (Klamt, Jonas, Buerger and Lohrenz,
# J. Phys. Chem. A 102, 5074 (1998)), the radius set of the 'cosmo' cavity
# convention, used unscaled. An element without one is refused by that
# convention rather than given a radius from another set.
COSMO_RADII_ANGSTROM = {
    'H': 1.30, 'C': 2.00, 'N': 1.83, 'O': 1.72, 'F': 1.72,
    'S': 2.16, 'Cl': 2.05, 'Br': 2.16, 'I': 2.32,
}


# The smallest residual the BSE/Casida Davidson (`LinearResponse.davidson`) may
# be asked for, as a multiple of machine epsilon times the largest particle-hole
# energy difference. The residual A x - omega x comes from block actions good to
# eps * ||A||, and ||A|| is that diagonal: the ISDF action at
# naphthalene/cc-pVDZ matches the dense blocks to 1.3 eps max(d). On
# Casida-shaped model problems (500 to 12000 pairs, max(d) 14 and 63 Ha) the
# solver reached 5e-14 to 1.5e-12 Ha, 15 to 110 eps max(d), and asked for less it
# stopped for want of a new direction. A tolerance under this -- 3e-12 Ha at
# max(d) = 15 Ha -- is refused before the first cycle.
DAVIDSON_FLOOR_EPS_MULTIPLE = 1e3
# pyscf `real_eig`'s own linear-dependence threshold, passed explicitly because
# the Davidson's preconditioner sizes corrections against it.
DAVIDSON_LINDEP = 1e-12
# Hartree. The residual below which a Davidson correction is sized for
# real_eig's linear-dependence test rather than handed over at its raw length
# r / (d - omega). Above it the raw length clears pyscf's absolute test and is
# left raw, so a solve at conv_tol >= 1e-5 (a root is only corrected while
# |r| > conv_tol) is pyscf's own unsized iteration.
DAVIDSON_SIZED_RESIDUAL = 1e-5
# The smallest part of a sized Davidson correction that may lie outside the
# trial subspace, as a fraction of the correction, for it to be added; nearly
# dependent directions fill the subspace and its projected (A-B) block loses
# definiteness. With every correction sized, 1e-6 broke down on 1 of 24
# Casida-shaped model problems at conv_tol 1e-8 and 2 at 1e-10, 1e-4 and 1e-3
# on none of 48. As used, sized below DAVIDSON_SIZED_RESIDUAL, 1e-3 converges
# 48 of 48 at 1e-8 and 47 at 1e-10.
DAVIDSON_MIN_NEW_FRACTION = 1e-3
# The largest residual |H z - omega M z| of a Casida subspace solution,
# relative to max |H| max |z|, that pyscf's LU-based subspace solver may
# leave before the pencil is solved again by a symmetric-definite eigh
# (`trial_space.subspace_eigen`). Its error grows as eps cond(sigma - pi)^2,
# and a trial pair with |x| close to |y| makes that condition large; its root
# error runs at about 5 max |H| times this residual. Water/cc-pVDZ
# BSE@LRC-wPBEh: one cycle at cond 1.2e3 left 1.6e-9 and S1 2.2e-9 Ha too
# high, the others at most 2.4e-14. Benzene/cc-pVDZ BSE@HF, 12 roots at
# conv_tol 1e-9: cycles at 2.7e-13 to 1e-10 left roots 1e-12 to 5e-10 Ha off,
# and at 1e-11 a solve that stopped on a 9.3e-12 cycle was 3.7e-11 Ha off
# the dense roots; at 1e-13 every solve met them to 2.8e-13.
DAVIDSON_SUBSPACE_RESIDUAL_TOL = 1e-13

# The projected Casida Hessian [[a, b], [b, a]] of a Davidson cycle with an
# eigenvalue below -this x max |H| proves the Hessian not positive definite
# ((A - B) or (A + B) not): a trial vector with a negative Rayleigh quotient,
# whatever the basis' conditioning, which round-off alone puts at about 1e-15
# x max |H|. The subspace solver keeps positive roots only, so without this
# test a problem with an imaginary root returned the real roots above it as
# its lowest (a model of 120 pairs, omega^2 = -0.0024 Ha^2: converged to
# the second root in 10 cycles); nitrosomethane aug-cc-pVDZ, LRC-wPBEh, full
# BSE has min eig(A + B) = -0.0017 Ha at max |H| about 2 Ha.
DAVIDSON_INDEFINITE_TOL = 1e-10
# The one symmetric Davidson (`Solvers.davidson.solve_symmetric`): its default
# residual tolerance and cycle cap; the bounds its davidson1 linear-dependence
# threshold is held between (1e-2 |r|^2, never looser than pyscf's own 1e-14
# and floored well above round-off: a vector orthogonalized to a squared norm
# of 1e-22 still has ~6 honest digits left); and the norm below which a
# direction projected off the converged set counts as null.
DAVIDSON_TOL_RESIDUAL = 1e-6
DAVIDSON_MAX_CYCLE = 200
DAVIDSON_LINDEP_FLOOR = 1e-22
DAVIDSON_LINDEP_CEILING = 1e-14
DAVIDSON_NULL_DIRECTION = 1e-8
# The distributed non-symmetric Davidson (`Solvers.distributed_davidson`): one root followed by its largest weight on
# a target unit vector, rows split over the ranks. Its cycle cap; the eigenvalue-change tolerance that joins the
# binding residual norm (DAVIDSON_TOL_RESIDUAL); Ritz values with |Im| below DIST_DAVIDSON_RITZ_IMAG_TOL count as real;
# the default subspace size; the diagonal of the padding rows (far above every physical entry, so their correction
# vanishes); the floor of |diag - e| in the correction (and of a restart partner's norm); and the norm below which a
# Gram-Schmidt remainder is dependent.
DIST_DAVIDSON_MAX_CYCLE = 200
DIST_DAVIDSON_TOL_EIG = 1e-12
DIST_DAVIDSON_RITZ_IMAG_TOL = 1e-8
DIST_DAVIDSON_MAX_SPACE = 16
DIST_DAVIDSON_PAD_DIAGONAL = 1e6
DIST_DAVIDSON_DENOMINATOR_FLOOR = 1e-8
DIST_DAVIDSON_LINDEP = 1e-10
# At a thick restart the subspace keeps DIST_DAVIDSON_KEEP Ritz vectors (the current and the previous one); the
# self-consistent omega of an omega-polynomial operator is iterated at most DIST_DAVIDSON_OMEGA_MAX_CYCLE times
# inside the subspace per outer step.
DIST_DAVIDSON_KEEP = 2
DIST_DAVIDSON_OMEGA_MAX_CYCLE = 100


# Share of a rank's own slice of the fitted tensor that the distributed DF
# build (`Base.factorization.distributed_df`) may hold in the transients of its exchange.
# The build cuts the three-centre integrals by AO-pair column and stores them
# by auxiliary row, so every round holds four buffers of (naux, block width):
# the two integral buffers, the piece this rank sends and the pieces it
# receives. Sizing the block against the slice rather than against free memory
# keeps the peak near the slice the split exists to fit: at 0.5 the build
# peaks at 1.5x the slice, where a single exchange of the whole column layout
# would peak at 3x.
DF_EXCHANGE_TRANSIENT_FRACTION = 0.5

# The largest exchange buffer (GB) of a rank's density-fitted J/K build on its
# auxiliary rows (`distributed_df.DistributedDF`): pyscf's K loop holds
# (2, rows, nao, nao), so a block takes at most DF_JK_BLOCK_GB / (16 nao^2)
# auxiliary rows, never more than pyscf's own 240 and never fewer than 4. A
# function of nao alone, not of the free memory, so the K sum's order and bits
# are the same in every run. At nao 1090 a block is 26 rows (0.49 GB), where
# pyscf's 240 rows are 4.6 GB.
DF_JK_BLOCK_GB = 0.5
# The working set (GB) of the DF particle-particle ladder (`SingleReference.common.df_ladder`):
# the integral slab or the auxiliary chunk it holds at once when the caller names none.
DF_LADDER_BLOCK_GB = 2.0

DF_JK_BLOCK_ROWS_MAX = 240

# The least time (s) between two writes of the SCF's checkpoint file in a
# distributed SCF (`distributed_df.distributed_mean_field`). pyscf writes it
# after every cycle, on rank 0, and the other ranks wait for that write at the
# next collective: on a shared file system 0.16 s a cycle of a 1300-function
# molecule. Throttled, a cycle's write is skipped while the last one is younger
# than this, and the newest cycle is always written when the loop ends, raise
# or no raise, so a restart repeats at most this much of the SCF. 0 writes
# every cycle, as pyscf does.
SCF_CHKFILE_INTERVAL_S = 60.0

# Rows of the orthonormal-basis DIIS error matrix in one block of the
# distributed DIIS (`distributed_diis.DistributedCDIIS`): a block is made by
# one rank, eight GEMMs of (rows, nao, nao), and blocks are dealt round-robin.
# Fixed, not cut from the rank count, so a block is the same arithmetic at every
# rank count and the DIIS coefficients are the same bits; 32 rows keep the GEMMs
# BLAS-3 sized (41 blocks at nao 1297).
DIIS_ROW_BLOCK = 32

# An SCF DIIS extrapolation (`Base.pyscf.scaled_diis`) drops the eigen-directions
# of its bordered DIIS matrix below this fraction of the largest eigenvalue,
# after the error-overlap block is scaled to a largest diagonal of one: a
# direction is dropped where the stored error vectors are linearly dependent to
# about double precision, not where they are small. pyscf's own cut is 1e-14
# absolute on the unscaled matrix, which drops every error direction once the
# errors fall below about 1e-7.
DIIS_RELATIVE_LINDEP = 1e-14

# The most memory (MB) a rank's block of the distributed XC quadrature may plan
# for (`distributed_df.DistributedNumInt`): pyscf's block loop sizes its AO
# values by the max_memory it is handed, which is rank 0's free share and so
# several GB on a large node, at every rank count. Capped, a block of AO values
# stays near 1 GB (some 19 000 points at nao 1300, 6 000 at nao 4000, both
# large BLAS-3 blocks), and the points' blocking, the order of the sums inside a
# rank's partial, does not depend on the free memory.
XC_BLOCK_MAX_MB = 1000

# What one SCF call and one f_xc response of an XC quadrature cost together at
# a grid point, for the estimate that divides the grid over ranks
# (`distributed_df._screening_costs`), in the time of one screened product of
# two AOs. Per pair of AOs the screening keeps: the f_xc call's density and both
# potential matrices. Per AO it keeps: values and gradients contracted into a
# density and scaled by a potential. The last two are charged for every AO of
# the molecule at every point: the values and gradients of one AO, and one term
# of the product of the values with the occupied orbitals (BLAS does it faster
# than the screened loops). pyscf skips absent shells in both, so blocks at the
# edge are priced too high; in the clocked parts of GGA quadratures that gave
# the two numbers (902 and 1818 functions, 4 ranks x 8 threads) both were nearly
# equal over the ranks. All steer the load balance only, never a result beyond
# the order of the sum over points.
XC_COST_PAIR_PRODUCTS = 3
XC_COST_KEPT_AO = 12
XC_COST_AO_VALUES = 40
XC_COST_ORBITAL_PRODUCT = 0.4

# pyscf's quadrature (`numint.nr_rks`, `nr_rks_fxc`) screens pairs of AOs at
# this multiple of the grid's own AO cutoff.
XC_PAIR_CUTOFF_FACTOR = 1e2

# The digest `mpi_grid.agreement` compares across ranks: an array's C-ordered
# bytes as 64-bit words u_i, summed mod 2^64 against W[i mod L] c[i div L],
# with W and c odd words of one PCG64 stream drawn from this seed and L the
# block length below. One changed word always changes the sum (an odd weight is
# invertible mod 2^64); changes in several words cancel only where their
# differences stand in the ratio of pseudo-random weights, ~2^-64. Any fixed
# seed serves: it changes every digest, never a verdict between ranks running
# one tree.
AGREEMENT_DIGEST_SEED = 1
# 64-bit words per block of that digest; a throughput knob only (4096 is the
# fastest block length measured for the uint64 matrix-vector product over the
# blocks, which runs far faster than blake2b over the same bytes).
AGREEMENT_DIGEST_BLOCK = 4096

# Weight of the normalized cold start 1/d added to the lowest converged Casida
# root's normalized X - Y when the (A - B) probe's Davidson starts after the
# Casida Davidson (`LinearResponse.probe`). (A - B) is block diagonal over the
# pair irreps and the root lies in one of them, so the root alone would confine
# the subspace there; 1/d has weight in every irrep. At 0.1 a tenth of the
# start reaches the other irreps while the root still carries most of it, so
# the warm start reaches the sign certificate in fewer block actions than 1/d
# alone.
PROBE_START_MIX = 0.1

# How the Hellmann-Feynman adjoint of a BSE root is realized. 'explicit'
# contracts the Casida vectors against the three-index blocks B[P, i, a] of
# `gradients.gwbse.bse_isdf.bse_cache`, (naux, nocc, nvir) each, ten of them alive at
# once; 'grid' is the reverse of the ISDF block action
# (`gradients.gwbse.isdf_bse_adjoint`), which closes over the grid and forms no
# three-index block at all. The same derivative to rounding, not the same
# bits, so the vocabulary is spelled once for the chain and the record.
BSE_ADJOINTS = ('explicit', 'grid')

# Grid points per row tile of the grid BSE adjoint
# (`gradients.gwbse.isdf_bse_adjoint`). Fixed, never derived from a memory
# budget or a rank count: a GEMM's bits depend on its call shape, so one tile
# sequence is what lets the rows be handed to their owners unchanged. Each
# rank holds its own row tiles and streams the other ranks' column tiles,
# so a pass keeps a handful of (256, M) and (256, naux) tiles alive.
BSE_ADJOINT_TILE_ROWS = 256

# Blocks of a rank's share of C_ov (its pair columns, naux * ceil(nocc*nvir /
# ranks) * 8 bytes) the explicit residue backend of the quasiparticle solves
# holds at once: its columns of C_ov, and inside each residue evaluation or
# push one more of that size; in the reverse pass also the state's Cov_bar.
# `qp_space_time.explicit_residue_gb` sizes the route by them against the
# rank's max_memory, and the route is refused where they do not fit.
EXPLICIT_RESIDUE_BLOCKS = 3

# Auxiliary rows per slab of W_bar in the distributed grid BSE adjoint
# (`gradients.gwbse.isdf_bse_adjoint`): slab s is summed by rank s % nranks
# over the grid tiles in tile order, and the slabs are then gathered verbatim.
# Fixed, like BSE_ADJOINT_TILE_ROWS and for the same reason: a slab is a
# GEMM's row count, so it must not follow the rank count. The grid index is
# cut in BSE_ADJOINT_TILE_ROWS tiles on both sides of every M^2 product, so
# one pass holds (2 nT + 4) (tile, tile) blocks, 6.3 MB, not (rows, M) tiles.
BSE_ADJOINT_AUX_ROWS = 256

# The largest C int: a count a 32-bit LAPACK, MPI or libcint argument holds.
INT32_MAX = 2 ** 31 - 1

# The dimension at which a dense symmetric eigensolve of a method's final matrix
# (ADC, Casida) leaves the local LAPACK: distributed by ELPA over the ranks, or on
# a visible GPU under layout.eigh_device 'auto'. The default of
# `LayoutNumerics.eigh_distribute_min`.
EIGH_DISTRIBUTE_MIN_DIM = 5000

# Elements per block of a device array's fixed-order sum (`Base.utils.device
# .fixed_order_sum`): each block is summed by one matrix-vector product with a
# ones vector, whose order the BLAS fixes on a given device, and the blocks'
# sums are added on the host correctly rounded. The block moves the sum's last
# bits only; it is fixed so that a sum has the same bits whatever the rank
# count, run or tile placement.
DEVICE_SUM_BLOCK = 4096

# The largest count one MPI call may carry, in elements of the call's
# datatype. mpi4py hands the library an MPI_Count only where the library has
# the MPI-4 large-count routines (MPI_Allreduce_c, ...), which Open MPI 5.0.x
# does not provide; its fallback narrows the count to a C int and raises
# MPI_ERR_ARG past 2^31 - 1, a count proj(tau) and D pass at large M, so every
# collective of `Base.utils.parallel.mpi_grid` moves at most this many float64 per
# call, in windows; below it a call is one window, the unchunked call itself.
MPI_COUNT_MAX = INT32_MAX

# The window, in float64, through which a collective of
# `Base.utils.parallel.mpi_grid` on a communicator spread over several nodes
# moves its data: a buffer each thread keeps for the run. An array the caller
# has just allocated sits in fresh pages that the network must register before
# every transfer (glibc maps each array above 32 MB on its own and unmaps it
# when it is freed); a broadcast of 40 MB slices into fresh arrays between two
# nodes ran 36 times slower than into one reused buffer. 128 MiB a thread.
MPI_STAGE_DOUBLES = 2 ** 24

# Seconds between two looks at a pending non-blocking barrier by a rank that
# waits while another rank of its node computes alone (`on_root_with_node_cpus`).
# A blocking MPI wait spins a core per waiting rank; this one sleeps, so the
# computing rank has the node's cores. A latency knob only: the wait ends at
# most this long after the computation.
NODE_IDLE_POLL_S = 0.01

# Seconds a rank whose part of a shared step raised waits for the other ranks
# to end theirs (`mpi_grid.agreed`). They may sit in a reduction this rank
# never enters, which only the end of the job resolves; or they still compute,
# at most the stretch between two reductions, whose length on the largest forces
# is not measured. Too short ends a job that could have stopped with its
# record, too long idles the nodes. Ranks that raised nothing wait without a
# limit.
RANK_FAILURE_WAIT_S = 1800.0
# ... or this share of the time that rank had worked since the ranks last
# compared, where that is longer: a force of hours may end hours apart where the
# work is uneven, and the wait then costs at most this share of what an abort
# would throw away.
RANK_FAILURE_WAIT_SHARE = 0.25
# Seconds after which a rank still waiting prints its error: the job's wall clock
# may come before the end of the wait.
RANK_FAILURE_REPORT_S = 10.0
# the same for the threads of a simulated group
SIMULATED_FAILURE_WAIT_S = 120.0

# Relative Coulomb-energy error above which the ISDF-K mean field
# (`Base.factorization.isdf_jk.ISDFJK.check`) warns that its grid is weak, on the first density the SCF
# asks about: benzene/cc-pVDZ on `optimize_atomic_radii`'s default single
# descent puts 0.31 Ha of error into a single J element and collapses the SCF
# by 129 eV, while K stays good to 5e-3.
ISDF_JK_CHECK_TOL = 1e-3

# Fraction of max_memory that the distributed ISDF-K SCF
# (`Base.factorization.distributed_isdf_jk`) lets this rank's rows of Z take, for the two
# operators a range-separated functional asks for; above it Z's blocks are
# formed per K build from G = M^T V instead ('factored'). The serial ISDFJK's
# 'auto' mode takes a third for its whole Z, and so does this: the SCF's own
# buffers, the DFT grid and the fit's peak need the rest. Read from the budget,
# not from what the process holds at the moment, so one input always takes one
# mode; rank 0's decision.
ISDF_SCF_KERNEL_MEMORY_FRACTION = 0.33

# The exchange guard after every converged ISDF-K SCF (`isdf_exchange_guard`):
# dE_x = E_x(ISDF-K) - E_x(DF on the same -jkfit set) at the final density,
# one density-fitted K build. Measured, PBE0/def2-TZVPP: healthy SCFs sit at
# 0.01 mHa (thiophosgene), -0.23 mHa (selenoformaldehyde, shipped Se row) and
# -1.8 mHa (a denser constructed Se row); the variational collapse of
# selenoformaldehyde, where the SCF fills near-null overlap directions in which
# the fitted K is up to 11x the density-fitted one, sits at +68 mHa to -200 Ha,
# some of it with the SCF flagged converged. Above WARN: warned and flagged
# 'isdf_exchange_offset'. Ha.
ISDF_EXCHANGE_OFFSET_WARN = 2e-3

# The refusal of the same guard: the state is unphysical, and the SCF fails
# (`ISDFExchangeCollapse`, a StepFailed a walk catches), when the fitted
# exchange at the converged density overshoots the density-fitted one by more
# than this fraction, |tr(D K_ISDF) - tr(D K_DF)| / tr(D K_DF). Relative, so
# the bar does not tighten with the size of the molecule. Measured: healthy SCFs
# <= 1e-4; a coarse 200-point AO-product fit on formaldehyde/cc-pVDZ 1.2%
# (warned and flagged, not refused); selenoformaldehyde's bad unconverged
# state 0.4%; its collapsed one +1000%.
ISDF_EXCHANGE_OVERSHOOT_REFUSE = 0.05

# The working set of the guard's density-fitted exchange
# (`isdf_exchange_guard.df_exchange_trace`): one block of three-index
# integrals (aux rows x nao x nao), GB. The guard needs tr(D K_DF) alone, which
# it builds from the occupied block (naux, nocc_r, nocc) a rank holds, so the
# dense (naux, nao, nao) tensor pyscf's DF K stores (21.7 GB at 902 AOs,
# 178 GB at 1818) is never formed.
EXCHANGE_GUARD_BLOCK_GB = 1.0

# The second guard signal, on every ISDF-K SCF the guard sees: the largest population
# of the density in an overlap eigenvector direction whose eigenvalue is below
# ISDF_NULL_OVERLAP_CUT (s_u u^T D u, at most 2 for a closed shell). Measured on
# selenoformaldehyde/def2-TZVPP (two such directions, S_min 6.2e-4): 2e-4 in the
# guess, 2e-5 converged on DF; a collapsed ISDF-K state fills them (density
# matrix elements ~1/S_min). Where the final value is both GROWTH x the first
# cycle's and above FLOOR the SCF fails (`ISDFExchangeCollapse`): the density
# sits where the fit is worst. The floor keeps a guess of 1e-6 from refusing
# 1e-5.
ISDF_NULL_OVERLAP_CUT = 1e-3
ISDF_NULL_POPULATION_GROWTH = 10.0
ISDF_NULL_POPULATION_FLOOR = 1e-2

# The serial ISDFJK's row block when `layout.block` is None: the Hadamard
# argument and, factored, the rebuilt Z rows (2 x b x M doubles) take
# ISDF_JK_BLOCK_MEMORY_FRACTION of max_memory, at least ISDF_JK_BLOCK_MIN_MB,
# and the block has at least ISDF_JK_BLOCK_MIN_ROWS rows. Read from the budget,
# never from what the process holds at the moment, so one input always takes
# the same blocks and the same bits.
ISDF_JK_BLOCK_MEMORY_FRACTION = 0.25

ISDF_JK_BLOCK_MIN_MB = 200

ISDF_JK_BLOCK_MIN_ROWS = 16

# Auxiliary functions per slab of the metric V (or its attenuated form) that
# the distributed ISDF-K SCF evaluates at a time to form G = M^T V: a slab is
# a GEMM's column count, so it is fixed by the basis and not by the rank
# count, and no rank holds V whole: naux^2 doubles, where a slab is 512 naux.
ISDF_SCF_METRIC_SLAB = 512

# Bytes of one thread's temporary in the element-wise work of the ISDF fit's
# three-centre pass (`Base.factorization.separable_ri`): a shell block's test co-densities
# are screened and built a slab of grid rows at a time, and its kept
# (mu nu|P) rows gathered a slab of auxiliary functions at a time, so no
# block is ever whole and each slab is made, scaled and reduced while it is
# still in cache. A cost knob only: every element is the same product whatever
# the slab.
FIT_ROW_CHUNK_BYTES = 4 << 20

# Edge, in grid points, of the square tiles in which the replicated ISDF fit
# (`Base.factorization.separable_ri`) writes the transpose of its Gram matrix's lower block
# triangle into the upper one while balancing it: a tile's transposed read
# touches one cache line and one page per source row, 256 of each. A cost
# knob only: every element is the same two products whatever the tile.
FIT_TRANSPOSE_TILE = 256

# The trial space the Casida/BSE Davidson (`LinearResponse.davidson`) holds
# before pyscf's `real_eig` collapses it. real_eig sizes that space from its
# process-wide MAX_MEMORY (4000 MB), so the trial pairs it holds fall as the
# pair space grows, and a collapse keeps only the nroots Ritz vectors and
# applies the action to them again: a solve that collapses takes more cycles
# and block actions than one that never does, its top roots converging last.
# The space is raised to DAVIDSON_SPACE_CYCLES of real_eig's per-cycle
# increment, never past what this rank's memory holds of its four
# pair-space-long holders per trial pair and never below real_eig's own bound,
# so a solve that fits within real_eig's own space runs pyscf's iteration.
# Where no allocation says what this rank's memory is (a single machine
# outside SLURM, whose max_memory is pyscf's process default), the whole
# holders are held within DAVIDSON_SPACE_GB instead.
DAVIDSON_SPACE_CYCLES = 50
DAVIDSON_SPACE_GB = 16
# Cycle cap of the gradient chain's Davidson: three trial spaces of
# DAVIDSON_SPACE_CYCLES increments, so a solve whose space collapses twice
# still reaches its tolerance. It differs from the solver's default cap of 100
# cycles only for a solve that needs more.
BSE_FORCE_MAX_CYCLE = 3 * DAVIDSON_SPACE_CYCLES

# Bohr. Largest atomic displacement over which a Casida Davidson along a walk
# starts from the previous geometry's converged vectors, carried into this
# geometry's orbitals (`davidson.DavidsonWarmStart`), rather than from unit
# vectors alone: the SCF warm start's rule, for the same steps.
DAVIDSON_WARM_START_MAX_SHIFT = SCF_WARM_START_MAX_SHIFT

# Fraction of this rank's max_memory (the allocation's share a job hands pyscf,
# `Base.utils.parallel.memory.allocation_max_memory_mb`) that the Davidson's trial space
# (`LinearResponse.davidson`) may take together with the block action's own
# working set (its kernel rows and tiles and one batch's buffers), counted
# on the pair rows this rank holds. One half is real_eig's own rule, which
# gives its holders half of max_memory; the action's arrays come off that half
# rather than out of the other, which the factors, W, the mean field and the
# setup's gathered D hold. On a large system the half left beside the action
# holds more trial pairs than DAVIDSON_SPACE_CYCLES asks for, so the cycle
# bound binds and the iteration path does not depend on the rank count.
DAVIDSON_SPACE_FRACTION = 0.5

# Pair rows per tile of the Casida/BSE Davidson's trial space distributed over
# ranks (`LinearResponse.trial_space`): a rank holds the rows of its
# contiguous run of tiles of V, W, U1 and U2. Fixed, never derived from a rank
# count: a GEMM's bits depend on its call shape, so one tile sequence is what
# makes the row products the same bits at every rank count. A cost knob
# otherwise: a tile of this height costs about what the untiled rows do, a
# smaller one more per row, and the tile count bounds how unevenly the ranks'
# runs of tiles can split the pair space.
DAVIDSON_PAIR_TILE = 1024

# The diagonal the Casida/BSE Davidson (`LinearResponse.davidson`) divides its
# residuals by: 'bare', the pair energies d = eps_a - eps_i, or 'screened',
# d - (ii|W|aa), the diagonal of the screened direct term in the fit's own
# gauge (the bare Coulomb's for TDHF, nothing for RPA). The singlet's Hartree
# diagonal 2(ia|ia) is left out: added, it converged slower. The screened
# diagonal is the default: it is closer to the diagonal of A where the
# screened attraction binds the pairs, so a BSE solve takes fewer cycles and
# block actions to the same roots, and holds whole a trial space the bare one
# collapses. RPA's diagonal is d either way; 'bare' stays selectable, and it is
# what a solve that must reproduce a bare-preconditioned iteration asks for.
DAVIDSON_PRECONDITIONER = 'screened'
DAVIDSON_PRECONDITIONERS = ('bare', 'screened')

# Grid rows per tile of the screened preconditioner's fitted densities
# D^T (X_o o X_o) and D^T (X_v o X_v) (`LinearResponse.davidson`): tile t is
# rows [4096 t, 4096 (t + 1)) of the grid, formed whole by the rank holding
# its first row, and every tile's (naux, n_occ + n_vir) addend is added in
# tile order (`ordered_chain_sum`). Fixed by the grid, never by the rank
# count; a tile's squares are 4096 (n_occ + n_vir) doubles beside the
# (naux, n_occ + n_vir) sum.
DAVIDSON_DIAGONAL_TILE = 4096

# Bohr within which an explicit set of ISDF shell radii counts as the shipped
# table row for the same (element, basis, auxbasis, counts). Both sides are
# float64 (one read back from the JSON table, one held by the caller), so
# agreement is either exact to the last bit or the two are different grids:
# neighbouring rows differ in the second decimal, and a run-time
# re-optimization onto another local minimum lands 1e-3 Bohr or further away.
# This tolerance absorbs decimal round-tripping and nothing else; it is not a
# statement that two grids this close are interchangeable.
ISDF_RADII_MATCH_TOL = 1e-10

# Bytes of W(i.omega) - I per chunk of the omega -> tau transform of the
# space-time self-energy (`GW.imaginary_time`): the frequencies are folded into
# Wt(i.tau) a chunk at a time, naux^2 doubles a frequency. The chunk is also
# the association of that sum (one GEMM per chunk, added in chunk order),
# which the row-distributed transform keeps, so it is fixed by naux alone and
# never by the rank count.
SCREENED_CHUNK_BYTES = 2 << 30

# Working set, in GB, of one occupied tile of the density-fitted folded
# ADC(2) operator (`eeADC.ee_ri_fold`): the tile holds a handful of
# (n_tile nvir, nocc nvir) doubles-shaped blocks, and its size moves only the
# memory and the GEMM shapes, never a number beyond the summation order.
EE_RI_TILE_GB = 8.0

# Working set, in GB, of one tile of the density-fitted spin-orbit mean field
# (`Base.pyscf.spin_orbit_mean_field`, two_electron='ri-somf'): a block of the
# spin-orbit three-centre integrals or of the fitted occupied half-transform.
# It moves the memory and the GEMM shapes, and the summation order with them.
SOMF_RI_TILE_GB = 1.0

# The two-electron terms of the spin-orbit mean-field operator: 'somf' the
# exact integral pass, 'ri-somf' the same operator with its density side
# fitted in a named auxiliary basis, 'amfi' its one-centre blocks alone.
SOC_TWO_ELECTRON_TERMS = ('somf', 'ri-somf', 'amfi')
# The one-electron operators a run may declare: 'x2c' the exact two-component
# operator, 'breit-pauli' its leading term.
SOC_ONE_ELECTRON_TERMS = ('x2c', 'breit-pauli')

# Spin-component scaling (c_os, c_ss) of the doubles in ADC(2): SCS (Grimme,
# J. Chem. Phys. 118, 9095 (2003); Hellweg, Gruen and Haettig, Phys. Chem.
# Chem. Phys. 10, 4119 (2008)) and SOS (Jung, Lochan, Dutoi and Head-Gordon,
# J. Chem. Phys. 121, 9793 (2004)), the factors of Turbomole's ricc2.
ADC2_SPIN_SCALING = {'scs': (6.0 / 5.0, 1.0 / 3.0), 'sos': (1.3, 0.0)}

# Auxiliary functions per chunk while the occupied/virtual factors of the
# folded ADC(2) operator are transformed from the AO three-index tensor; the
# chunk holds (n_aux_chunk, nao, nao) doubles.
EE_RI_AUX_CHUNK = 128

# ---------------------------------------------------------------------------
# Root finders, static screening, ISDF span and grid identity, reaction-field fit
# ---------------------------------------------------------------------------

# Separable-RI factors on near-null AO combinations (`separable_ri`): the
# relative Coulomb residual of an orbital density against its RI-V fit beyond
# which the factors do not represent it. ISDF_DENSITY_RESIDUAL_TOL selects the
# S-normalized overlap eigenfunctions of `represented_span`, which also drops
# every eigenvalue below ISDF_SPAN_OVERLAP_FLOOR (coefficient norms above
# 1e3); ISDF_ORBITAL_RESIDUAL_TOL refuses a set of orbitals
# (`refuse_unrepresented_orbitals`). Measured on CBP gas aug-cc-pVDZ at
# (24,15,9,3): worst virtual density 1.9 and min eig(A - B) -1.7 Ha.
ISDF_DENSITY_RESIDUAL_TOL = 1e-2

ISDF_ORBITAL_RESIDUAL_TOL = 5e-2

ISDF_SPAN_OVERLAP_FLOOR = 1e-6

# A span held at one count of overlap eigenvectors over a walk
# (`isdf_jk.span_confined`): the factor by which its smallest kept eigenvalue
# may fall under the cut it was counted at, or its largest dropped one rise
# above it, at another geometry before the count no longer fits the cut
# there; beyond it the mean field is warned about and flagged
# 'span_count_strained'.
SPAN_COUNT_STRAIN = 10.0

# The smallest relative gap (s_k - s_d) / s_k between the smallest kept and the
# largest dropped overlap eigenvalue at which the force of a span cut again at
# every geometry is taken (`mean_field_surface.span_response_force`). The
# kept span turns at dS_dk / (s_k - s_d) per Bohr: the slope is exact for any
# gap, but it describes a smaller neighbourhood as the gap shrinks. The two
# eigenvalues at a cut of 1e-4 move by about 1e-4 per Bohr (def2-TZVPP), so at
# 0.05 the gap closes within about 0.05 Bohr, one walk step. On twelve
# aromatics and cyanides cut at 1e-4 or 1e-5 (def2-TZVPP) it is 0.26-0.83.
SPAN_RESPONSE_GAP_MIN = 0.05

# The overlap eigenvalue below which a run with no declared cut drops AO
# combinations, counted once at its input geometry and held along its walks
# (`isdf_jk.mbpt_overlap_cut`, `photophysics.chain.span_choice`): the value
# pyscf >= 2.13 drops below inside every SCF by itself
# (`scf.hf.overlap_zero_eigenvalue_threshold`), which MBPTcode's SCFs never
# take (`isdf_jk.keep_every_direction`) so that the count is one decision and
# not one per SCF. The same cut is taken with an older pyscf, which cuts
# nothing by itself: the numbers do not depend on the pyscf version.
OVERLAP_NULL_CUT = 1e-6

# A mean field handed to a dense surface lies in the surface's frozen span when
# its orbitals' AO coefficients move by at most this (relative to their
# largest) under the projection onto that span; otherwise it is solved again
# there (`dense_surfaces.span_held_factory`). H2/cc-pVDZ with one direction
# cut: 1e-16 for the reference's own mean field, 3e-5 for one cut again
# 1e-4 Bohr away (linear in the displacement).
SPAN_HELD_TOL = 1e-8

# A refusal names at most ISDF_REFUSED_ORBITALS_NAMED orbitals, worst first;
# the fitted densities D^T X_mo^2 are summed in tiles of
# ISDF_FITTED_DENSITY_ROWS grid rows.
ISDF_REFUSED_ORBITALS_NAMED = 12

ISDF_FITTED_DENSITY_ROWS = 4096

# A UHF Casida exciton whose charge amplitude chi_a for orbital p has norm below
# this is an M_s = 0 triplet component, which the restricted singlet spectrum
# does not hold: it is dropped from the singlet-only PSD sums (PSD1/5/6/8) so a
# closed shell gives the RHF self-energy (agreement measured at 3e-9 eV on
# water/6-31G). The triplet modes PSD2/4/7/9 keep it, as the spin-orbital eh
# pair does.
UHF_PSD_CHARGE_AMPLITUDE_MIN = 1e-5

# Ha. Scan windows of the quasiparticle root search (`qp_equation.
# find_qp_root`) on a self-energy known pointwise, eps -+ half width: (|eps|
# above which the tier applies, half width). Deeper states have
# larger corrections and their satellites sit further out.
QP_SEARCH_WINDOW_TIERS = ((0.0, 0.5), (1.5, 1.0), (4.0, 2.0))

# The graphical quasiparticle solution of AMS's analytic GW code, which the
# BSE(2) paper's quasiparticle sequences follow (`BSE.second_order_qp`): one
# scan per orbital over eps_HF -+ h, h set by |eps_HF - mu| with mu halfway
# between the HOMO and the LUMO of the energies the poles sit at -- (that
# depth above which the tier applies, half width h), Ha -- and no wider
# window after it; the number of points is that of the paper's runs. Each
# sign change of the scan is bisected until its bracket is within the width
# (Ha), the steps at most, and AMS keeps the bracket's midpoint.
AMS_QP_WINDOW_TIERS = ((0.0, 0.5), (1.5, 1.0), (4.0, 2.0))
AMS_QP_GRID_POINTS = 100
AMS_QP_BISECTION_WIDTH = 1e-4
AMS_QP_BISECTION_STEPS = 30
# Elements of one (frequency x pole) block of a broadened pole sum evaluated
# on a grid (`BSE.second_order_qp.pole_sum`): 32 MB of doubles.
QP_POLE_SUM_BLOCK = 1 << 22

# Floor on |Z| below which the periodic root scan (`pbc_self_energy.
# qp_energy_g0w0`) counts a root as a pole artifact (Z -> 0 beside a pole of
# Sigma_c) when it reports how many roots a metal's band has. Not a
# quasiparticle threshold: that is QP_WINDOW_Z_MIN.
PBC_QP_Z_MIN = 0.05

# Ha. Bisection tolerance of the periodic root scan's sign changes.
PBC_QP_ROOT_TOL = 1e-10

# Periodic GW and RPA (Periodic/):
# PBC_RPA_NFREQ: Gauss-Legendre points of the periodic dRPA frequency
#   quadrature (RI-V and THC routes).
# PBC_RPA_WINDOW_ERROR: a frequency grid that integrates the response of a
#   transition inside the transition window with a larger relative error than
#   this is warned about. The error of the default grid rises steeply where
#   e_max/e_min passes 300 to 400; gapped systems of light atoms, all electrons
#   included, stay below 250.
# PBC_ISDF_CHOLESKY_STOP: the pivoted Cholesky point selection stops once the
#   largest Schur-complement diagonal falls to this times the first.
# PBC_ISDF_REGULARIZATION: ridge on the ISDF normal equations, relative to
#   trace(Z)/n. Z is Hermitian PSD by construction but is deliberately driven
#   towards rank deficiency -- more interpolation points means a better fit AND
#   a worse-conditioned Z -- so the solve is regularized rather than assumed
#   safe.
# PBC_KERNEL_NEGATIVE_TOL: a Coulomb kernel value below -this times
#   max(its largest, 1) is negative and refused (it would make V^q indefinite).
# PBC_METRIC_EIG_FLOOR: an eigenvalue of the RI-V Coulomb metric below -this
#   times the largest is negative and refused; one below +this times the
#   largest is a linear dependency of the auxiliary basis and is dropped.
# PBC_CAVITY_LEAK_WARN, PBC_CAVITY_LEAK_MAX: the fraction of the electron density
#   outside the cavity of a slab's environment (`pbc_solvent_screening`), which the
#   reaction field leaves out, that is flagged and that is refused. For a layer of H2
#   between water, 1% misses about 0.03 of 1.1 eV of the HOMO's own reaction energy and
#   0.1 eV of the LUMO's, what G0W0 levels are asked to be good to; 10% misses a fifth
#   of the HOMO's and two fifths of the LUMO's, so that the levels are no longer
#   those of this environment.
# PBC_FITTING_RATIO: the ratio between neighbouring exponents of the even-tempered
#   fitting basis made from the orbital basis (`pbc_rpa.even_tempered_fitting_basis`).
# PBC_K_HEAD_TOL: |k| below which a momentum counts as zero, where the 2pi/k of
#   a slab is replaced by what the sum over the k-mesh misses.
# PBC_SLAB_SUM_CUT: the sum over the k-mesh and the integral behind the kernel
#   of a slab at zero momentum (`pbc_slab_limit`) end smoothly at this over
#   sqrt(N A), N in-plane k-points of a cell of area A. At 70 the images in real
#   space, where the two differ, are smeared by 1/70 of their distance.
PBC_RPA_NFREQ = 32

PBC_RPA_WINDOW_ERROR = 0.2

PBC_ISDF_CHOLESKY_STOP = 1e-10

PBC_ISDF_REGULARIZATION = 1e-10

PBC_KERNEL_NEGATIVE_TOL = 1e-10

PBC_METRIC_EIG_FLOOR = 1e-10

PBC_CAVITY_LEAK_WARN = 0.01
PBC_CAVITY_LEAK_MAX = 0.1

PBC_FITTING_RATIO = 2.0

# Density-fitted integrals made on plane waves (`pbc_damped_integrals.flag_cost`) are flagged above this many plane waves, summed over
# the pairs of k-points, and above this memory (GB). On two cores one set of integrals of a layer of Li on 4x4, 3.7e8 waves, takes at
# least 9.5 hours at the pace of the first 12 of its 256 transforms of orbital products, 133 s each; the rest of the work was not timed. A layer of
# Li and Na on 4x2, whose Na has its 2s and 2p shells, had taken 37 GB after two and a half hours
PBC_FIT_WAVES = 1e8
PBC_FIT_MEMORY_GB = 8.0

PBC_K_HEAD_TOL = 1e-8

PBC_SLAB_SUM_CUT = 70.0

# A metal slab (`pbc_slab_metal`). The levels at the Fermi surface of a coarse mesh hold more or less than the Drude weight by a factor;
# beyond this one, in either direction, the mesh is flagged. Free-electron films at the density of Al, smearing 0.01 Ha: 0.4 to 2.2
# from 4x4 to 8x8 in the 1x1 cell
PBC_SLAB_DRUDE_SCALE_MAX = 3.0
# Combinations of the densities of its levels below this share of the largest (singular values) are left out
PBC_SLAB_DENSITY_CUT = 1e-7
# A negative polarizability of the transitions between bands is flagged above this share of the response of the levels at the
# shortest transfer. The recoil that the model leaves out makes up to 0.05 in such films
PBC_SLAB_TRANSITIONS_NEGATIVE = 0.1
# A level is flat where levels within a smearing width of it at the neighbouring k-points hold more than this share of its orbital
PBC_SLAB_FLAT_SHARE = 0.5
# The share of the constant part of the interaction at zero momentum by which the static screened interaction and its limit from small
# frequencies may differ: flagged above the first, refused above the second. Two layers of Al on 4x4 leave 0.02 of it with the whole
# static response, and 0.05 with a third (closed form, `SlabMetalScreening.constant_left`)
PBC_SLAB_CONSTANT_LEFT = 0.05
PBC_SLAB_CONSTANT_LEFT_MAX = 0.25
# Velocities at the Fermi surface (`pbc_fermi_velocity`): the step of k over the smearing width (bohr^-1 per Ha), about v d/T = 0.1 to 0.2,
# whose square over twelve is the relative error; and the largest difference (Ha) of the levels from those of the matrices
PBC_VELOCITY_STEP = 0.1
PBC_VELOCITY_LEVEL_TOL = 1e-4
# Levels closer than this share of the smearing width are one multiplet there, and so are levels closer than the second number (Ha) at any
# width: the grids of a mean field split a true one by 1e-7 to 4e-5 Ha
PBC_VELOCITY_MULTIPLET = 0.03
PBC_VELOCITY_MULTIPLET_SPLIT = 5e-5

# Occupation-weighted response (`pbc_occupations`): pairs whose occupation
# difference falls below PBC_OCCUPATION_THRESHOLD carry no useful weight and
# would contribute a zero row to A - B (0/0 for a degenerate pair), so they are
# dropped; measured cost on a Li monolayer: 0.0008% of the weight. Occupations
# are integer when every mo_occ is within INTEGER_OCCUPATION_TOL of 0 or 2.
PBC_OCCUPATION_THRESHOLD = 1e-4

INTEGER_OCCUPATION_TOL = 1e-8

# In the static screened interaction of a metal a level filled by less than this share, or to within it, counts as empty or full
# (`pbc_occupations.screening_occupation`): 0.01 of two electrons, 5.3 widths from the Fermi level
PBC_STATIC_FILLING_CUT = 0.005

# The self-energies of `pbc_self_energy` with partly filled levels that are no Fermi function leave out the Bose function
# n_B(Omega) beside f/2 and 1 - f/2, and warn unless the lowest Omega exceeds this many smearing widths: n_B is
# 5e-5 at 10 widths and 0.6 at one. That n_B is also the bar above which a partly filled level counts as more than a
# smearing tail (`pbc_occupations.has_fermi_surface`).
PBC_THERMAL_BOSON_RATIO = 10.0

# The Fermi level of the quasiparticles of a metal (`pbc_quasiparticle_mu`): the levels within this many smearing widths
# of the mean field's Fermi level are counted to find it, with any other whose filling changes, and it is flagged where the spread of the quasiparticle shift over
# the Fermi surface leaves it open by more than this (Ha, 0.05 eV). A quasiparticle lies closer to the Fermi level than its
# level by the pole strength Z: at Z = 0.7 one from the edge holds 4e-4 electrons or holes.
PBC_QP_MU_WINDOW = 12.0
PBC_QP_MU_SPREAD = 0.05 / HARTREE_TO_EV

# A periodic quasiparticle energy from imaginary frequencies (`pbc_isdf_gw.continuation_spread`) is flagged where the fits
# on all of them, on the even and on the odd ones give energies that differ by more than this (Ha, 0.05 eV). In bulk Al the
# levels 1.7 to 4.3 eV above the Fermi level differ by 0.3 to 2.4 eV, the one next to it by 0.03 eV.
PBC_QP_CONTINUATION_SPREAD = 0.05 / HARTREE_TO_EV

# Another root of a periodic quasiparticle equation is named beside the one taken where the search takes it once the pole strength
# of one of the two changes by this (`pbc_isdf_gw.second_roots`), and one no stronger than this is left out. Measured for bulk Al
# on 5x1x1 with noise of 1e-12 Ha in the self-energy: of 17 moves of a level by 1 to 5 eV, 0.05 names 6, 0.1 names 10 and 0.2
# names 12, but 0.2 also names three times as many levels that stayed. The fits on half of the frequencies tell of the others.
# At Z = 1, where the search changes over too, a smaller one gains nothing: of 634 levels of bulk Al, a lithium layer and
# diamond, 32 are named with any value from 0 to 0.1 there.
PBC_QP_SECOND_ROOT_MARGIN = 0.1
# levels that its message names
PBC_QP_SECOND_ROOT_NAMED = 6

# k-mesh symmetry (pbc_symmetry): an operation is used only if its AO rotation
# carries every overlap S^k onto S^{Sk} to this; Si gth-dzvp meets it at 4e-11,
# the precision of the lattice sums.
KMESH_SYMMETRY_TOL = 1e-8
# An operation that a crystal has only nearly may miss the overlap by this (1/bohr) times the distance by which it misses
# the crystal: a wide bound on the slope of the Bloch overlaps, about 1/bohr for Si gth-szv. A wrong AO rotation is far above it.
KMESH_OVERLAP_SLOPE = 100.0
# A Cartesian rotation orthogonal to this is used as it is, and pyscf's matrix of a p shell has to equal it to this: pyscf's
# Euler angles take a cosine within 1e-12 of 1 as 1
KMESH_ROTATION_TOL = 1e-13

# A walk step whose evaluation raises `StepFailed` is retried from the last
# accepted geometry with the radius times WALK_STEP_SHRINK, by the Cartesian
# walker and by geomeTRIC alike; below WALK_TRUST_MIN_BOHR (Bohr, the norm of
# the 3N-vector step) the radius has collapsed and the walk stops.
WALK_STEP_SHRINK = 0.25

WALK_TRUST_MIN_BOHR = 2e-3

# The trust radius of the Cartesian walker after an accepted step: times
# WALK_TRUST_GROW (capped at the walk's maximum) where the energy fell by more
# than WALK_TRUST_GROW_RATIO of what the quadratic model predicted, times
# WALK_TRUST_CUT where it fell by less than WALK_TRUST_CUT_RATIO, unchanged in
# between.
WALK_TRUST_GROW = 1.3
WALK_TRUST_GROW_RATIO = 0.75
WALK_TRUST_CUT = 0.5
WALK_TRUST_CUT_RATIO = 0.25

# A BFGS update is skipped unless the secant curvature dg.dx exceeds this
# fraction of |dx||dg|: below it the pair carries no curvature the update
# could keep positive definite.
BFGS_CURVATURE_FLOOR = 1e-10

# A walk that reaches its iteration cap while every one of its last
# WALK_DESCENDING_STEPS evaluations lowered the energy ran out of steps on the
# way down (a soft mode), it did not stall: it is flagged
# 'walk_budget_exhausted_descending' instead of 'walk_not_converged', and a
# relaunch resumes it from its checkpoint with a fresh budget.
WALK_DESCENDING_STEPS = 5

# A trial step refused because a frozen orbital group MIXED with orbitals
# outside it (`ConventionsLost` naming them) is not a step too long: the walk
# refreezes the conventions at the last accepted geometry with those orbitals
# absorbed into the group and retries the step at the same radius; a refusal
# of that retry, before any step is accepted, refreezes again and retries at
# WALK_STEP_SHRINK times the radius. At most WALK_CONVENTION_REFREEZES_MAX
# counted refreezes per walk; past them, when absorbing grows nothing, or when
# the rebuild would hold the groups that refused (`optimize.rebuild_repeats`),
# the refusal is an ordinary rejected step. A refreeze that grows the absorbed
# orbitals or pins a new quasiparticle, within REFREEZE_TOL_MEV, is free: it
# does not count (on benzene S1 at aug-cc-pVTZ, ten switched pairs tie one
# after another along one walk, each absorbed within 0.1 meV). A refreeze that moves the energy at
# the last accepted geometry by more than REFREEZE_TOL_MEV is a new surface,
# not the old one continued: the walk starts a new round there (the walk's
# starting radius and Hessian; the shortened radius after a second refusal),
# at most WALK_CONVENTION_REFREEZES_MAX rounds; a jump past them ends the
# walk, flagged (`optimize`).
WALK_CONVENTION_REFREEZES_MAX = 4

# A new round of a walk whose jump is within WALK_ROUND_CARRY_MEV (meV) keeps
# the Hessian and trust radius the walk has built, instead of starting again
# on its starting ones (`optimize`). A rebuilt surface moves the energy and
# the gradient at the last accepted geometry, and its curvature far less: on
# the emitter walks the jumps that started rounds ran from a few meV to some
# tens, and the Hessian re-learned from the starting guess cost six to twelve
# steps of about an hour. A jump past this size changes the surface more than
# its conventions, and starts afresh. The carry is on probation: a rejected
# first step on the new round goes back to the walk's starting Hessian (and,
# on the Cartesian walker, radius, unless the frozen groups refused the step:
# then the shortened radius stays where it is the smaller one).
WALK_ROUND_CARRY_MEV = 20.0

# Bohr. A resumed geomeTRIC walk is given the points of the run it was stopped
# in again, as geomeTRIC asks for them (`optimize.held_point`). On one machine
# it asks for the same bits. On another the round-off of its internal
# coordinates' back-transformation is in the way; a geometry within this of
# the held one is that one: the force differs by about 1e-6 Ha/Bohr over it in
# the stiffest bond, hundreds of times below GEOM_OPT_CONV.
WALK_REPEAT_TOL_BOHR = 1e-6

# The walk's step cap and its trust radius (Bohr, the norm of the 3N-vector
# step). The first step is taken on a guessed Hessian, and a longer one can
# carry a quasiparticle root far enough that the root followed from the last
# geometry is no longer the one of largest weight.
WALK_MAX_CYCLE = 50
WALK_TRUST_BOHR = 0.1
WALK_TRUST_MAX_BOHR = 0.5
# ... and those of a mean-field ground state's own relaxation
# (`optimize.relax_ground_state`): no quasiparticle root to carry, so the
# first step may be as long as a ground-state optimizer takes
WALK_GROUND_MAX_CYCLE = 100
WALK_GROUND_TRUST_BOHR = 0.3

# Largest relative error of the auxiliary representation of the reaction field
# a solvated run accepts: || G_fit - G || / || G || over the pair densities of
# the SOLVENT_RI_PROBE_ORBITALS highest occupied x lowest virtual orbitals, G
# the cavity potential of a pair density and G_fit that of its Coulomb fit
# (`SolventScreening.fit_residual`). vtilde_PQ itself is the exact cavity
# contraction; the residual is the fit's missing tail on the cavity, and it
# converges with the auxiliary set's diffuse functions (an even-tempered set
# reaches the exact contraction to 0.02 meV). Measured, IEF-PCM toluene,
# PBE0, static-W BSE: the basis's own -ri set gives 3.9-6.1% at cc-pVDZ
# (water 6.1%: S1 +10.0, T1 -4.7, dEST +14.6 meV; formaldehyde and planar
# DMABN: <= 1.3 meV) and 1.4-1.5% at aug-cc-pVDZ (<= 5 meV); cc-pvdz-ri on
# aug-cc-pVDZ gives 12.6-16.8% and 20-44 meV.
SOLVENT_RI_RESIDUAL_MAX = 0.08

SOLVENT_RI_PROBE_ORBITALS = 20

# Turning rate (rad per Bohr of one nuclear coordinate) above which an atom's
# covariant ISDF frame is reported (`separable_ri.frame_turning_record`). The
# rate is 1/gap of the atom's neighbour-tensor eigenvalues times its slope:
# 0.3-3 rad/Bohr on ordinary atoms (water 0.9, DMABN twisted amine N 3.0),
# 16.2 on DMABN's planar amine N and 18.9 on the ladder formaldehyde's carbon,
# where turning frames made the GH Hessian 2.7 percent asymmetric. Reported,
# not refused: Hessians and walks freeze the frames (`isdf_jk.FrozenFrames`).
FRAME_TURNING_RATE_BAR = 5.0

# The upfolded BSE's non-symmetric Davidson: residual norm, cycle cap, the
# floor on |theta - H_ii| of the diagonal preconditioner, and the norm below
# which a new direction counts as already spanned.
UPFOLDED_BSE_DAVIDSON_TOL = 1e-7

UPFOLDED_BSE_DAVIDSON_MAX_CYCLE = 100

UPFOLDED_BSE_PRECOND_FLOOR = 1e-8

UPFOLDED_BSE_LINDEP_TOL = 1e-8

# Relative imaginary part (|Im| / max(1, |Re|max) Ha) above which a returned
# upfolded-BSE root is complex: the dynamical BSE has no real solution there.
UPFOLDED_BSE_IMAG_TOL = 1e-6

# Orbital-energy separation (Ha), at the geometry the explicit set is decided
# at, below which neighbouring members on one side of the gap share a
# subspace of the quasiparticle Hamiltonian (`ExcitedStateChain(
# qp_hamiltonian=True)`), frozen with the set. Generous: a pair that later
# crosses stays in its subspace (matched by its span), and one that never
# mixes keeps its own corrections to second order in Sigma_pq / gap. Only the
# retired mode A solved H on a subspace, invariant to rotations inside it; in
# mode B the eigenvalues of a degenerate block of H are invariant, not its
# diagonal (`QPHamiltonian.block_energies`). DMABN/cc-pVDZ LUMO and LUMO+1 are
# 0.43 eV apart at R0 and cross on the S1 walk.
QP_HAMILTONIAN_WINDOW = 0.03

# Broadening (Ha) of the off-diagonal elements of the quasiparticle
# Hamiltonian at the roots (the retired mode A, which only a resumed record
# takes; mode B at mid-gap is unbroadened): each is taken as
# Re Sigma^c_pq(E_p + i eta), the diagonal roots at eta = 0. A far orbital's
# root lies among the satellites, where an element at eta = 0 can sit on a
# pole of the model; 0.1 eV removes that (water aug-cc-pVDZ, LRC-wPBEh: max
# |H_vv| 11.7 eV at eta = 0, 0.8 eV at 0.1 eV) and moves the lowest singlet
# and triplet of DMABN by under 5 meV between 0.05 and 0.2 eV.
QP_OFFDIAGONAL_ETA = 0.1 / HARTREE_TO_EV

# The default energy window (Ha) of the off-diagonal quasiparticle elements
# (`QPNumerics.offdiagonal`): orbitals with |eps - mu| below it, mu mid-gap.
# An orbital the pole model does not carry takes its elements on poles fitted
# to its own diagonal contraction; against explicit residues those are right
# to a median 26 meV per element within 20 eV and off by a median 337 meV
# (2.1 eV at most) beyond, and more poles do not mend it (DMABN cc-pVDZ,
# LRC-wPBEh, 256 members to 2 Ha). The window is cut at 20 eV, and a wider one
# asked for is warned about.
QP_OFFDIAGONAL_CUT = 20.0 / HARTREE_TO_EV

# Where the off-diagonal quasiparticle elements take Sigma^c
# (`QPNumerics.offdiagonal_at`). 'mu' (mode B of Kotani, van Schilfgaarde and
# Faleev, Phys. Rev. B 76, 165106 (2007)): at the mean field's mid-gap, between
# the poles, where the pole model converges (formaldehyde aug-cc-pVDZ, BHHLYP,
# the 20 eV window: S1 within 0.003 meV of exact residues at 12 to 36 poles).
# At each unit's own roots (mode A) the same window's S1 is 8 to 125 meV off
# and gets worse with more poles: mode A is retired and refused as an input
# ('roots'). A record written in mode A, or naming no mode, resumes in it as
# QP_MODE_A_RESUMED, so a resumed walk stays on its own surface.
QP_OFFDIAGONAL_AT = 'mu'
QP_MODE_A_RESUMED = 'roots_resumed'
# The off-diagonal window's amplitudes, contractions' adjoints and resolvent
# sums are cut into this many fixed blocks of orbital columns
# (`qp_window.WindowColumns`), dealt over the ranks: a rank holds its blocks'
# rows of every unit's amplitudes (the window's largest arrays, about twice
# the pairs' contractions), and the sums over the blocks are added in block
# order, so the bits are the same at any rank count up to this many ranks'
# worth of blocks. More blocks than ranks is what divides them; 64 covers the
# 8-32 rank layouts of large production runs, and a block is still a few
# orbitals wide at 900 orbitals.
WINDOW_COLUMN_BLOCKS = 64

# The switched pair coupling of the quasiparticle Hamiltonian
# (`QPNumerics.switch`): (Delta1, Delta2) in Ha. Two units on one side of the
# gap (a group, or one orbital alone) take their off-diagonal elements at the
# own roots scaled by s(Delta), Delta their quasiparticle gap: 1 below Delta1,
# 0 above Delta2, a quintic smoothstep between (C2). A pair that comes close
# only along a walk is then coupled and matched as one unit before it mixes;
# far apart the diagonal roots are untouched.
QP_SWITCH = (0.03, 0.1)

# A Kohn-Sham near-degenerate pair in mode B (`QPNumerics.ks_block`,
# `qp_ks_block`): (Delta1, Delta2) in Ha on the pair's Kohn-Sham gap. Two
# orbitals that the scheme couples, closer than Delta2 in the mean field, take
# every element of their 2x2 at one energy, the mean of their roots,
# Z-renormalized and solved once, blended in by a quintic smoothstep of the
# gap (1 below Delta1); mode B alone, diagonal at the roots and coupling at
# mid-gap, follows how the two Kohn-Sham orbitals mix where they cross. DMABN
# aug-cc-pVDZ, LRC-wPBEh, TDA, A_sw, on the line between the S0 and S1 minima:
# virtuals 41/42 2.2 meV apart split to 0.591 / 1.381 eV in mode B and S1 rises
# 98 meV off its line; on the pair the lower level is 0.711 eV at the crossing
# and at 48-52 meV either side, as the group solved at its roots gives, and S1
# lies on its line within 0.6 meV. At 48-52 meV the rule and mode B alone
# agree to 0.05 meV in S1, so the blend is on where it changes nothing.
QP_KS_BLOCK_SWITCH = (0.002, 0.006)

# Where a Kohn-Sham pair's one-energy linearization holds (`qp_ks_block`,
# `pole_gate`): (m0, m1, m2, m3) on each eigenvalue m of M = 1 - Sigma^c'(ebar),
# the pair's 2x2 at the mean of its roots. The pair's weight is multiplied by
# f(m_1) f(m_2), f rising by a quintic smoothstep from 0 at m0 to 1 at m1 and
# falling from 1 at m2 to 0 at m3 (C2), so the pair takes the plain mode B
# elements where a pole of its self-energy lies at ebar. A self-energy with
# one Lehmann structure has M >= 1; the pair's 2x2 is assembled from the two
# orbitals' own pole models and the coupling's, which need not share one, and
# within a fraction of a mHa of a pole M turns indefinite (Z changes sign) or
# large (K pinned to ebar). C3H2 (triplet-minimum geometry), BHandHLYP,
# aug-cc-pVDZ, TDA, A_sw: virtuals 17/18, 1.8 mHa apart in the mean field,
# ebar 0.19 mHa from a pole, eig M = -31, 70; every pair away from a pole on
# that and three other molecules has eig M in [1.008, 1.146], weight 1.
QP_KS_BLOCK_POLE_GATE = (0.5, 0.75, 3.0, 6.0)

# The switched pairs a forward read are taken by the next forward's frequency
# pass (`QuasiparticleSet._forward_pairs`), on the solves it makes anyway, so
# the switch reads them from the tape instead of a second pass of solves and
# slice fetches over the same frequencies; the same bits, each pair being its
# own contraction on the same solve. They are held whole on every rank, three
# copies of (nfreq, norb) a pair at the reduction's peak, and taken only while
# they fit in this fraction of what is left of a rank's budget; the rest go on
# the second pass. Taken pairs are dropped for the next forward (the second
# pass again) where they come to more than QP_SWITCH_FORWARD_EXCESS times the
# pairs the switch read.
QP_SWITCH_FORWARD_MEMORY_FRACTION = 0.5
QP_SWITCH_FORWARD_EXCESS = 2.0

# A second pass of pair contractions over at least this many distinct states
# (`qp_space_time.pair_contraction_blocks`) is made by column-block Gram
# products (`gram_pair_contraction`): every state's columns move once a
# frequency group and one triangular solve serves them all. The streamed
# kernel fetches every left state again for each round of PAIR_TILE_MEMBERS
# right members, a traffic that grows with the square of the states and was
# the stage at hundreds of them (ACRXTN + 4 mCP, aug-cc-pVDZ: 557 states,
# 64,914 pairs, more than 13 h). The two kernels agree to the last places,
# not bitwise, so above this count the forward takes no switched pair on
# its solves (`QuasiparticleSet._switch_candidates`): every switched pair is
# then made by the one kernel, whatever memory is left.
QP_PAIR_GRAM_MEMBERS = 64

# The quasiparticle Hamiltonian of one subspace solved to self-consistency
# (`sum_over_poles.subspace_hamiltonian`): the largest element (Ha) of the
# residual e0 + Sigma^c[H] - H at which the Newton takes its last step, and
# the cap on its steps (from the frozen seed one or two steps suffice).
QP_SUBSPACE_TOL = 1e-13

QP_SUBSPACE_MAX_ITER = 200

# The IR grids of a Dyson equation on the imaginary axis (`GW.dyson.ir_grid_rule`):
# omega_max = IR_OMEGA_MAX_FACTOR x (largest |eps - mu| + largest transition),
# beta = IR_BETA_GAP_FACTOR / smallest |eps - mu|, and the Matsubara sampling
# widened to reach about IR_MATSUBARA_REACH x omega_max, the IR size estimated
# from above by IR_SIZE_GUESS (measured on Ne/cc-pVDZ: beta at 100 / min|eps - mu|
# and a reach of 1.12 make the self-consistent cycle diverge).
IR_OMEGA_MAX_FACTOR = 3.0

IR_BETA_GAP_FACTOR = 25.0

IR_MATSUBARA_REACH = 6.0

IR_SIZE_GUESS = 100

# The window quasiparticle equation (`Solvers.qp_equation.solve_window_qp`):
# the eigenvalue of M(w) = F[D] + Sigma_c(w) on a window of levels followed by Newton
# until a step is below QP_WINDOW_ROOT_TOL (Ha), at most QP_WINDOW_MAX_ITER
# steps; a step longer than QP_WINDOW_STEP_CAP (Ha) is halved, which keeps the
# eigenvalue on its level across the poles near the start.
QP_WINDOW_ROOT_TOL = 1e-11

QP_WINDOW_MAX_ITER = 100

QP_WINDOW_STEP_CAP = 0.05

# The window of that equation (`QPNumerics.matrix_levels`, `matrix_valence`):
# the eigenvectors of F[D], FOV_WINDOW_LEVELS levels on either side
# of the gap, the occupied ones only within FOV_VALENCE_WINDOW_HA (Ha) of the
# mid-gap mu, so that no core level enters.
FOV_WINDOW_LEVELS = 8

FOV_VALENCE_WINDOW_HA = 3.0

# The two choices of the quasiparticle problem on the window: the reference
# (`QPNumerics.f_ov`) 'none', the route's own orbitals with Sigma_x - v_xc, or
# 'rotated', the semicanonical orbitals of h + J - K/2 with its ov block f_ov;
# and the static self-energy update (`QPNumerics.static_update`) 'none',
# 'dlin' (F of the linearized density) or 'dyson' (F of the density of the
# Dyson G solved once with Sigma_c).
FOV_MODES = ('none', 'rotated')

STATIC_UPDATES = ('none', 'dlin', 'dyson')

# The grid subspace of the space-time BSE (`IsdfNumerics.subspace`,
# `LinearResponse.space_time_subspace`): the Casida problem projected on the
# pair products u_P(ia) = X_Pi X_Pa of orbitals on space-time points
# P = (r, tau), X_Pi = phi_i(r) e^{e_i tau}, X_Pa = phi_a(r) e^{-e_a tau}.
# ST_SUBSPACE_RATIO is the number of space-time vectors per orbital before the
# dependent ones are dropped (ratio n / len(taus) spatial points of the ISDF
# grid, each at every tau); at 20 about 13 n of them stay, and the HOMO and
# LUMO of octane (cc-pVDZ, GWGammaInf at HF with BSE screening) lie within
# 0.05 meV of the full Casida problem. ST_SUBSPACE_TAUS are the tau values in
# units of 1 / (e_LUMO - e_HOMO).
ST_SUBSPACE_RATIO = 20.0

ST_SUBSPACE_TAUS = (0.0, 0.5, 1.0, 2.0, 4.0)

# The dependent vectors are dropped twice: a pivoted Cholesky factorization of
# the metric S = (Xo Xo^T) o (Xv Xv^T) stops at ST_SUBSPACE_PRUNE_TOL times its
# largest diagonal, and the eigenvectors of the kept metric below
# ST_SUBSPACE_METRIC_TOL times its largest eigenvalue are left out of the
# orthonormal basis (a Cholesky factor of a nearly singular S would amplify the
# near dependence; at 1e-10 instead of 1e-14 the lowest exciton of ethane moved
# by 1.2 eV with every grid point kept).
ST_SUBSPACE_PRUNE_TOL = 1e-12

ST_SUBSPACE_METRIC_TOL = 1e-14

# Precision of the W^1/2-dressed three-index tensor and of the exchange rows of
# the subspace build: 'double', or 'single' (half the memory of the tensor,
# quasiparticle energies moved by a few 1e-5 meV on octane); the metric, the
# Hartree rows, the closing products and the solve stay in double.
ST_SUBSPACE_PRECISIONS = ('double', 'single')

# The spatial points are the pivots of a column-pivoted QR of a random sketch of
# the pair vectors weighted by 1/Delta_ia^2 (Delta^-2 = sum_k w_k tau_k
# e^{-Delta tau_k} on the minimax time grid of ST_SUBSPACE_SKETCH_NODES nodes),
# ST_SUBSPACE_SKETCH_OVERSAMPLE columns per point, drawn from the generator
# seeded with ST_SUBSPACE_SKETCH_SEED and carried from the grid into each
# orbital space (`subspace_points.orbital_draw`), so the same molecule picks the
# same points on every run, whatever phases its orbitals come with.
ST_SUBSPACE_SKETCH_NODES = 8

ST_SUBSPACE_SKETCH_OVERSAMPLE = 1.25

ST_SUBSPACE_SKETCH_SEED = 7

# Eigenvalues of an orbital space's grid Gram x^T x below this fraction of the
# largest are left out of the sketch's whitening (`subspace_points.orbital_draw`).
ST_SUBSPACE_SKETCH_GRAM_TOL = 1e-12

# The sketch's points stop where its pivoted QR's diagonal falls below this
# fraction of the first entry: further points lie in the span of the earlier
# ones to rounding, and which one is named depends on the BLAS and its threads
# (`subspace_points.sketch_pivots`).
ST_SUBSPACE_SKETCH_RANK_TOL = 1e-12

# Each grid point's sketch row is weighted by 1 + this x u, u uniform on [0, 1)
# from the sketch's generator, so symmetry-equivalent points (rows of equal
# norm) are not told apart by rounding (`subspace_points.sketch_pivots`).
# Well above the QR's norm-downdating error (~sqrt(eps)), small beside the
# sketch's own randomness.
ST_SUBSPACE_SKETCH_TIE_SPREAD = 1e-3

# The linearized density of the grid-subspace route (`GW.space_time_vertex`)
# writes every pole denominator as an exponential sum, 1/x ~ sum_k w_k
# e^{-x s_k} and 1/x^2 ~ sum_k w_k s_k e^{-x s_k} (the second for the
# divided differences of the occupied-occupied and virtual-virtual double
# poles), the tabulated minimax time grid of the run's pole range
# (`Base.utils.grids.exponential_sum`): the smallest tabulated size of at least
# ST_SUBSPACE_LAPLACE_NODES nodes that represents both to LAPLACE_SUM_TOL
# relative. At 12 nodes the tables reach 7e-8 on octane's range (cc-pVDZ, 1 to
# 28 Ha) and 6e-7 on water's (1 to 49 Ha); a sum of 4e-6 moved water's one-shot
# energies by less than 1e-6 eV. A range 500 wide takes 18. The table replaces
# a nonlinear fit whose optimizer stopped at platform-dependent node sets, some
# of them cancelling by 1e4: its density moved by 2e-5 eV between two runs.
ST_SUBSPACE_LAPLACE_NODES = 12

LAPLACE_SUM_TOL = 1e-6

# A restart of the linearized density reads partial sums only from a run with
# the same pole energies: their sum, smallest and largest must agree to
# CKPT_POLE_RTOL relative. The same points and orbitals reproduce the poles
# only to about 1e-8 relative under threaded BLAS (1.4e-8 measured on
# dodecane over four ranks), and partial sums mixed at that level move the
# density by as little; another point set moves the count or the poles by far
# more.
CKPT_POLE_RTOL = 1e-6

# The orbital gauge of a run that wrote space-time vectors or partial sums is
# carried into a reading run by U = C_old^T S C, block by block (occupied,
# virtual). U is snapped to its signed permutation where it is one to
# MO_GAUGE_SNAP_TOL (the same gauge or flipped signs: unsnapped, its 1e-16
# noise reaches the window Newton and moves a restarted energy by 5e-8 eV),
# and a U that is not orthogonal to MO_GAUGE_ORTHO_TOL (another orbital space)
# is refused.
MO_GAUGE_SNAP_TOL = 1e-8

MO_GAUGE_ORTHO_TOL = 1e-6

# A U that mixes orbitals of different energies is refused as well: the
# vectors and partial sums carry factors of e^{e tau} per orbital, which a
# rotation carries over only within (near-)degenerate levels. The test is
# max |U^T diag(e) U - diag(e)| <= MO_GAUGE_ENERGY_TOL (Ha); degenerate pairs
# split by the SCF convergence (1e-6 Ha) and rotated give 1e-6 at most.
MO_GAUGE_ENERGY_TOL = 1e-5

# A points file of the subspace vectors or a checkpoint of the linearized
# density is read only at the geometry it was written at, every coordinate
# within SUBSPACE_FILE_GEOMETRY_TOL_BOHR (Bohr): a displaced geometry moves the
# poles by less than CKPT_POLE_RTOL long before the vectors are right.
SUBSPACE_FILE_GEOMETRY_TOL_BOHR = 1e-8

# The linearized density of the grid-subspace route prints a progress line at
# most every DLIN_PROGRESS_S seconds (the row blocks done and an estimate of
# the rest), and with a checkpoint path writes its partial sums at most every
# DLIN_CHECKPOINT_S seconds, at a row-block boundary.
DLIN_PROGRESS_S = 300.0

DLIN_CHECKPOINT_S = 1800.0

# The Newton steps a group that stopped above QP_SUBSPACE_TOL takes once more
# to report how far it is from self-consistency (the size of that step, Ha).
QP_SUBSPACE_PROBE_STEPS = 1

# A group of more orbitals than QP_SUBSPACE_DENSE_MAX is solved without its
# n^2 x n^2 Jacobian: Newton's equation (1 - J) dH = residual by GMRES on the
# operator J (batched products over the poles, QP_SUBSPACE_POLE_CHUNK at a
# time, each rank taking its share of the poles), to the relative residual
# QP_SUBSPACE_GMRES_RTOL, restarted every QP_SUBSPACE_GMRES_RESTART
# iterations, at most QP_SUBSPACE_GMRES_MAXITER restart cycles. The fixed
# point is the same one: the Newton residual the iteration stops on is exact.
# A group of at most QP_SUBSPACE_DENSE_MAX orbitals takes the dense solve.
QP_SUBSPACE_DENSE_MAX = 24

QP_SUBSPACE_GMRES_RTOL = 1e-11

QP_SUBSPACE_GMRES_RESTART = 64

QP_SUBSPACE_GMRES_MAXITER = 100

QP_SUBSPACE_POLE_CHUNK = 256

# The QP-set reverse pass (`gradients.gwbse.qp_space_time.QPSetPass`) joins each
# state's B_p_bar terms in frequency order (`ordered_sliced_sum`, two
# collectives of every rank per sum). Consecutive states of one slice owner are
# summed together as one stacked sum, up to this many GB a rank (the busiest
# rank's share of their terms, stacked, sliced and packed, and the sums), so one
# sum carries several states: fewer collectives, the same additions and bits.
QP_CHAIN_BATCH_GB = 0.5

# Ranks a contour-deformation frequency of the QP set's forward pass is shared by
# (`gradients.gwbse.qp_space_time.forward_team`): each slice passes to one member of
# each team alone, so a rank receives 1/team of the slices and factorizes team times
# as many frequencies. A layout choice: who computes each (pair, frequency) entry,
# never what it is. 4 balanced the slice traffic against the extra factorizations
# and chi0 copies for a 71-atom emitter on aug-cc-pVDZ at 32 and 64 ranks.
QP_FORWARD_TEAM = 4

# The contour-deformation pair contraction (`cd_pair_contraction_multi`), a
# layout and never a truncation: each right member is solved at full width
# (one call a member, the slice's own shape), and the off-diagonal pairs
# wc_ij[k, q] = B_i[:, q]^T Z_j[:, q] are GEMMs over tiles of PAIR_TILE_STATES
# left states x PAIR_TILE_MEMBERS right members, one a column, the columns
# taken PAIR_COLUMN_BLOCK at a time and the tiles cut by the states' positions
# alone. Every entry's bits are set by these shapes, so they are constants:
# never read off a memory budget, a rank count or the pairs asked for. Held
# beside a factor: a right chunk's PAIR_TILE_MEMBERS slices and their [W - I]
# B_j a frequency, and one left tile's column block. For an emitter in four
# host molecules (about 600 states, naux about 52,000, 4,566 orbitals) that is
# about 15 GB beside one 21.6 GB factor.
PAIR_COLUMN_BLOCK = 64
PAIR_TILE_STATES = 32
PAIR_TILE_MEMBERS = 4

# How the tile GEMMs run: 'one_thread' deals the columns over the
# process's threads (`threads.row_map`) with BLAS held at one thread
# (`blas_single_threaded`), so a pair's bits do not depend on the thread
# count; 'threaded' runs them one after another on the BLAS pool.
PAIR_TILE_KERNEL = 'one_thread'
PAIR_TILE_KERNELS = ('one_thread', 'threaded')

# Interior samples of an interval between neighbouring poles that no bound
# certifies as holding exactly one root (`qp_equation.PoleSum`): a negative
# fitted amplitude at one of its ends, or negative ones nearby strong enough
# to bend f. The sign of f next to a pole is known from its amplitude, and a
# turning point of f between two samples is located on the closed-form slope,
# so the 0 or 2 crossings an interval with mixed-sign amplitudes holds are
# found. An unbounded outer interval is sampled on QP_GRAPHICAL_N_OMEGA points.
QP_POLE_INTERVAL_SAMPLES = 3

# The pole-aware grid scan of a self-energy known only pointwise
# (`qp_equation.SampledEquation`: contour deformation, analytic continuation).
# f = w - eps - Sigma rises with slope >= 1 between the poles of a
# positive-weight Sigma, so a grid cell whose secant slope is below
# QP_SCAN_SECANT_MIN hides a pole, and with it possibly a root beside it with
# no sign change at the cell's ends; such a cell is halved, at most
# QP_SCAN_SPLIT_DEPTH times, until the sign changes show.
QP_SCAN_SECANT_MIN = 0.5
QP_SCAN_SPLIT_DEPTH = 6
# Two roots of one scan cell closer than this many refinement tolerances are
# one root refined twice: a cell split around a satellite
# (`SampledEquation.solve`) keeps the root solved first and drops its copy.
QP_SCAN_ROOT_SAME = 10.0
# A followed root whose window holds no quasiparticle while the sum rule
# says one is missing: the satellite cells nearest it scanned finer for the
# root a pole hid beside it (`SampledEquation._hidden_beside`), at most this many.
QP_SCAN_HIDDEN_CELLS = 3
# The scan's points per window are QP_GRAPHICAL_N_OMEGA whether f has a
# closed-form slope or not. A cell must not hold a root, a pole and a second
# root, which show as one sign change: 40 points (25 mHa cells) lost the
# Z 0.54 root of water/cc-pVDZ's orbital 15 1.80 Ha up to its Z 0.37 partner
# 20 mHa away, which 150 points resolve.
# The pole strengths of every root of a positive-weight Sigma sum to one, so
# once the weights a scan window has refined leave no more than the largest of
# them for the brackets not yet refined, those cannot hold a larger weight and
# are passed over (`qp_equation._weighed_roots`). QP_WEIGHT_SUM_SLACK is the
# margin kept on that sum against the quadrature's error in each Z.
QP_WEIGHT_SUM_SLACK = 1e-3

# Width of the energy bins whose median correction is one knot, eV; probes
# within one bin of the window edge are left to the edge's explicit root.
OUTSIDE_CURVE_BIN_EV = 1.0

# Largest excursion, eV, of the curve's spline beyond the values of the two
# knots bounding an interval, read at the members' eigenvalues; a curve past it
# is kept, warned about and flagged at build time. Measured on the reference curves of LRC-wPBEh
# ISDF-K/cc-pVDZ: formaldehyde 0.046 (gas) and 0.005 eV (toluene), DMABN 0.15
# (gas) and 0.20 eV (toluene), all on the virtual side.
OUTSIDE_CURVE_OVERSHOOT_EV = 0.5

# Length, eV, over which the outside curve's tail past its outermost knot
# saturates: Delta = y_end + s_end * L * tanh(u / L), u the distance past the
# knot. Past the knots the curve has no data, so it holds the end value, as the
# tiers hold the nearest explicit correction, and leaves it by at most
# |s_end| * L; one bin (OUTSIDE_CURVE_BIN_EV), the knots' own resolution. The
# linear tail it replaces carried benzene-TCNE/cc-pVTZ's end slope -2.9 over
# 300 eV of virtuals (Delta -981 eV, 16 members across the window edge).
OUTSIDE_CURVE_TAIL_EV = 1.0

# Width, eV, of an interval between two neighbouring knots of an outside curve
# past which no cubic spans it: the knots on either side are separate natural
# splines, each leaves its end on the bounded tail (OUTSIDE_CURVE_TAIL_EV) and
# a quintic smoothstep carries one tail into the other, so the curve stays C2
# and inside the gap lies between the two tails. A cubic across a wide interval
# swings with the slopes at its ends: aniline/def2-TZVPP (LRC-wPBEh, dRPA,
# ISDF) had no knot between 156 and 621 eV, and its spline read -244 eV at
# 189 eV and -597 eV at 311 eV against knots of 6 and 24 eV. 50 eV is far wider
# than the spacing of the dense knots near the window and leaves a curve of
# regularly spaced far knots one spline.
OUTSIDE_CURVE_GAP_EV = 50.0

# Departure, eV, of an inner knot of an outside curve from the straight line
# through its two neighbours past which the knot is an outlier and dropped
# (worst first, its probes recorded as dropped): a bin of one or two probes
# whose median is one odd root. Aniline/def2-TZVPP (LRC-wPBEh, dRPA, ISDF): a
# one-probe knot at 150.0 eV read +21.4 eV between neighbours of 5.2 and 6.2
# eV, 16 eV off their line. The knots of that curve otherwise stay within 1.1
# eV of their neighbours' line. A knot whose neighbour lies a gap away
# (OUTSIDE_CURVE_GAP_EV), and the anchor, are not tested.
OUTSIDE_CURVE_OUTLIER_EV = 5.0

# Orbital energy, Ha, below which an orbital is a core level and no knot of
# the outside curve (qp.curve_core): a core level from a continuation route is
# not reliable data. -2 Ha (-54 eV) lies between the 2s valence of F (about
# -1.1 Ha in PBE0) and every 1s or 2p core of C to Cl (C 1s about -10 Ha).
OUTSIDE_CURVE_CORE_HA = -2.0

# Ritz pairs the Davidson tracks beyond the requested roots, Tamm-Dancoff and
# Casida alike, as max(floor, nroots // divisor). A root whose guess pair is
# dressed far below its own diagonal by couplings to high pairs starts as a
# Ritz value ABOVE the next root up, and a solve that corrects only the lowest
# nroots then converges on that next root instead: formaldehyde/cc-pVDZ
# triplet in toluene, 4 Tamm-Dancoff roots, returned 0.366009 Ha for a fourth
# root at 0.363695 Ha, every residual below 1e-9. A tracked extra pair is
# corrected until it converges or its residual interval lies above the highest
# requested root: theta - |r| for the Hermitian A, theta - r_S for the Casida
# problem, r_S the residual of J S in the metric S = [[A, B], [B, A]].
DAVIDSON_EXTRA_ROOTS_FLOOR = 2

DAVIDSON_EXTRA_ROOTS_DIVISOR = 2

# How a BSE state is followed between geometries beyond its index: by the
# overlap of its Casida vector with the last accepted one ('overlap'), or with
# the one chosen at the walk's first evaluation ('anchor').
ROOT_FOLLOWING = ('overlap', 'anchor')

# Auxiliary gauge of a static W handed to the ISDF BSE: the separable fit's
# symmetric V^-1/2 metric root. pyscf's cderi is L^-1-whitened, an orthogonal
# rotation of the same index, so a W in that gauge has the right shape and is wrong.
SEPARABLE_AUX_GAUGE = 'separable'


# Relative truncation of the IR singular values (Shinaoka et al., Phys. Rev. B
# 96, 035147 (2017)) for the molecular imaginary-axis grids: the IR transforms
# of `TimeFrequencyGrid.ir`, the default `IRBasis` and the finite-temperature
# Pade cap `ir_continuation_order`. Fits land near this accuracy.
IR_EPS = 1e-10

# Relative to max |a|: the skew part V^T A V - (A V)^T V (and B's) of the
# Casida Davidson's projected blocks that a symmetric block action leaves.
# Measured at most 8.8e-16 on water and benzene/cc-pVDZ (ISDF and DF, BSE,
# TDHF, RPA, one and three ranks); a grid reduction one row off its block
# leaves 1.2e-2 to 0.46 and roots converged 0.19 Ha low.
DAVIDSON_ACTION_SYMMETRY_TOL = 1e-8

# What a pin recorded under one BLAS may miss by under another, per quantity
# class (tests/pins.py; bitwise under the recording BLAS). Measured between MKL
# 2025.3, MKL 2021.4 (SSE4.2) and Accelerate.
# Energies, Ha: up to 1.4e-12 (water RPABSESurface[singlet]; mean fields 6e-14
# to 4e-13); a pole strength not read off a continuation holds to the same
# number, dimensionless.
PIN_CROSS_BLAS_BAR = 2e-12

# Forces and gradients, Ha/Bohr: 1.15e-9 to 2.2e-9 on MKL
# (surface_comm 1.15e-9 to 1.82e-9, outside_scissor R0 2.0e-9 to 2.2e-9), and
# 1.04e-8 on OpenBLAS (outside_scissor water, R0 + 0.05 Bohr on atom 0): the fit
# adjoint turns last-bit differences into this, so the bar is twice the
# same-machine ISDF gradient floor.
PIN_CROSS_BLAS_GRADIENT_BAR = 2e-8

# Quantities of an analytic continuation, which amplifies the fit's last
# bits: the Pade route's quasiparticle energy, Ha, and its pole strength Z,
# dimensionless (Z the continuation's derivative; st-pade HOMO Z missed by
# 5.6e-11 water, 2.1e-11 formaldehyde, 5.6e-10 thioformaldehyde).
PIN_CROSS_BLAS_CONTINUED_BAR = 1e-9

# Vectors and orbital coefficients, after sign alignment, under another BLAS
# than the one a pin was recorded on; dimensionless.
PIN_CROSS_BLAS_VECTOR_BAR = 1e-10

# Roots and matrix elements under another BLAS, Ha; it holds the GWGammaInf
# vertex self-energy's 1.2e-10 miss.
PIN_CROSS_BLAS_ROOT_BAR = 2e-10

# Two computations of one number on the recording machine (two solves, two
# routes, a run and an archived tree's run) are not bitwise: a BLAS reduction
# taken in another order reproduces only to an ulp (1.1e-16 Ha, one ulp of a
# 0.689 Ha operand, measured in one run in five). They are held
# to this many ulp of the larger of their magnitude and one unit (`same_bar`
# of tests/pins.py): the unit floor because a
# difference of O(1) operands keeps their ulps, not its own. 8 ulp: a few
# roundings of a reduction, far below every class bar (2e-12 Ha at its least).
PIN_SAME_ULPS = 8

# Two Davidson solves of one problem (two rank splits) each sit within their
# residual |r| <= conv_tol of an eigenvalue (Weyl: some eigenvalue lies within
# |r| of a Ritz value), so their roots differ by at most this many conv_tol.
PIN_DAVIDSON_ROOT_FACTOR = 2


# ---- the gradient and property layer: one Numerics object, the conventions,
# the refreeze outer loop and the rate table

# The three sublevels M = -1, 0, +1 of a triplet. A crossing that STARTS in a
# triplet (RISC, T1 -> S0) averages its rate over them, thermalized when the
# zero-field splitting is far below kT, so it carries |V|^2 / 3 where the sum
# over the final sublevels gives ISC the whole |V|^2.
TRIPLET_SUBLEVELS = 3

# The ISDF fit's choices (`IsdfNumerics`): the angular cutoff of the second
# index of its test co-densities, its pair screening and its Tikhonov shift.
ISDF_FIT_L_MAX_SECOND = 2

# Pair-screening threshold: a test co-density is dropped when its peak
# amplitude anywhere on the interpolation grid falls below this times the
# global maximum. It is what makes the pair count linear in system size.
#
# NOT a Schwarz bound, and it does not read as an accuracy target. A screened
# pair is not set to zero in the result -- the factorization is dense in the
# pair index, so it still returns a value there, just one no equation
# constrained. So the threshold is a statement about which CONSTRAINTS are
# redundant, and the failure is a cliff rather than a slope. Measured on
# benzene and naphthalene at cc-pVTZ, fit error relative to 1e-10:
#
#     1e-06   1.00x        76% / 58% of columns kept
#     1e-05   1.37x/1.97x  65% / 47%
#     1e-04    102x/136x   45% / 29%
#
# 1e-06 is free -- identical to four figures, and the BSE roots move under
# 0.03 meV at cc-pVDZ against the ~5 meV the grid itself contributes. There is
# nothing to harvest past it, so do not tune this looking for more.
ISDF_FIT_PAIR_TOL = 1e-6

# Their eq 9 regularization, "a reasonable parameter for double precision".
# Delesma, Golze and Rinke, reimplementing this in FHI-aims, report that "the
# inversion is numerically stable without L2 regularization" -- so derive 0.0
# (`Numerics.derive`) if the balanced Gram matrix is well conditioned for your
# grid, and compare.
ISDF_FIT_REGULARIZATION = 4e-7

# The smallest relative gap r_hi / r_lo - 1 between two radii of one Lebedev
# sub-shell of an atomic ISDF grid (`separable_ri.collapsed_shells`; the radii
# search cannot go below it, `separable_ri.SeparatedRadii`). Two such shells
# put their points on the same rays; their balanced test rows (unit diagonal
# in the fit's Gram matrix) have cosine c with 1 - c = a delta^2, so the pair's
# difference direction has Gram eigenvalue 1 - c. Measured on isolated atoms
# (def2-tzvpp C and H, aug-cc-pvtz Cl): a = 1-2 in the valence region,
# 4e-3..1e-2 at r = 0.05 Bohr and in hydrogen's tail at 10 Bohr. At
# delta = 0.03 every valence pair sits well above the Tikhonov shift
# ISDF_FIT_REGULARIZATION (4e-7); below about 1e-3 the shift decides the pair,
# i.e. the two shells are one shell with its points counted twice or three
# times. A search on free log radii returns such shells: of the 875 rows of
# the shipped table, 133 have a gap below 1e-4 (carbon def2-tzvpp/-ri
# 40,25,15,5 has three A1 shells within 7e-4 Bohr of 2.2857 Bohr).
ISDF_RADII_MIN_GAP = 0.03

# The search's floor follows resolvability, never below ISDF_RADII_MIN_GAP
# (`separable_ri.ResolvabilityWarp`): neighbouring radii are at least
# ln(1 + ISDF_RADII_MIN_GAP) apart in t, dt/d ln r = min(1, sqrt(a(r) / ref))
# with a(r) the pair coefficient above, measured on the atom. With ref = 1 the
# floor is 3 % where a >= 1 (the valence region) and widens where shells
# resolve worse: carbon def2-tzvpp/-ri gets 28 % at 0.05 Bohr (a = 9.6e-3),
# 3.9 % at 0.2 Bohr and 11 % at 10 Bohr, so every pair keeps 1 - c >= ~9e-4.
# Under a uniform 3 % floor the search packs about 15 carbon A1 shells below
# 0.2 Bohr at the floor, pairs with 1 - c ~ 1e-5: near-duplicate shells.
ISDF_RADII_RESOLVABILITY_REF = 1.0

# Elements past argon. Every radii row was searched in a box whose
# floor is 0.05 Bohr, inside a second-row 1s shell but outside a 4th-row core:
# the 1s x 1s product of Se or Br has <r> ~ 0.02 Bohr. The shipped Se and Br
# def2-TZVPP rows pin three or four radii at that floor (fit error 0.134 and
# 0.135, S and Cl 0.040; the Br row also has no A1 radius between 0.057 and
# 0.22 Bohr, its n = 2 shell), and the pivot parent, which interpolates
# between a row's smallest and largest radius, places nothing below it: the
# fitted exchange missed the core (Se S0 forces 5e-2 Ha/Bohr, SCF
# collapse). The 2nd-row rows press on the same floor in a milder form (S
# 0.050 0.061, Cl four radii at 0.050; S 1s x 1s <r> ~ 0.05 Bohr): at
# aug-cc-pVTZ the ISDF-K S0 force of thiophosgene was 1.0e-1 Ha/Bohr off
# density fitting (a C=S pair), CF2S 5.7e-2, at def2-TZVPP 8.4e-3. So:
#   * an atom with Z > ISDF_HEAVY_Z takes the table's row at the asked
#     counts, or where the table holds none the row of its lighter analog
#     (ISDF_HEAVY_ANALOG) scaled by the ratio of their Bragg radii
#     (`separable_ri.grid_row`): never refused;
#   * an atom with Z > ISDF_CORE_Z carries core shells in its pivot parent
#     (`ao_product_fit.heavy_core`),
#     on the sub-shells ISDF_CORE_SHELLS before the parent is densified: an
#     innermost radius ISDF_CORE_R_INNER_Z / Z, and inside ISDF_CORE_R_OUTER
#     (the n <= 3 shells) every gap of the row wider than a factor
#     ISDF_CORE_RATIO split into log steps. Only the pivot sees them: a fit
#     over every point of a core-filled grid is ill-conditioned
#     (selenoformaldehyde collapses, CBr2S +187 mHa), the pivot keeps a
#     well-conditioned subset.
#     (thiophosgene/aug-cc-pVTZ at 800 points an atom: 4.0e-2 -> 2.1e-4,
#     CF2S 2.9e-2 -> 4.8e-5; def2-TZVPP at 400: 8.4e-3 -> 3.7e-4).
# Elements up to neon read the table and build their parent as before; rows
# are never changed (a core-reaching search box was measured and rejected:
# core radii in a row ruin the tabulated fit, radii gate score 230-435 against
# 17-36 mHa per atom at 0.05 Bohr).
ISDF_HEAVY_Z = 18
# The pivot count per atom the 'isdf_heavy_tabulated_fit' warning names as
# the fix (`isdf_jk.heavy_on_tabulated_fit`): --scf-pivot-points
# ISDF_HEAVY_TABULATED_FIX_PER_ATOM x the atom count, for the ISDF-K mean field.
# Selenoformaldehyde BHandHLYP/def2-TZVPP at an S1 minimum: on the tabulated
# '40,25,15,5' fit E_KS is 122 meV below DF and moves 26 meV between R0's
# frozen frames and its own (a refreeze drift of +25 meV); at 2400 points
# 1.6 meV below DF and 0.4 meV.
ISDF_HEAVY_TABULATED_FIX_PER_ATOM = 600
ISDF_CORE_Z = 10
ISDF_CORE_SHELLS = ('A1', 'A2', 'A3')
ISDF_CORE_R_INNER_Z = 0.1
ISDF_CORE_RATIO = 1.26
ISDF_CORE_R_OUTER = 1.0
# A per-atom pivot count (`ao_product_fit.pivot_atoms`, the default count and
# a level's floor) counts an atom past neon (Z > ISDF_CORE_Z) as
# ISDF_HEAVY_PIVOT_WEIGHT atoms: its core products need about twice a light
# atom's points. Measured on the benchmark mean field (BHLYP, ISDF-K pivoted
# AO-product fit with core shells, factors at pivot threshold 1e-6), largest
# S0 force component ISDF-K - DF in Ha/Bohr at 400 points an atom / 400 a
# weighted atom: thiophosgene def2-TZVPP 3.7e-4 / 5.8e-5, aug-cc-pVTZ
# 2.5e-3 / 1.9e-4; selenoformaldehyde def2-TZVPP 1.1e-3 / 6.4e-4, CBr2S
# 8.8e-4 / 2.0e-4.
ISDF_HEAVY_PIVOT_WEIGHT = 2
# The per-atom count of an ISDF-K mean field's default pivot count
# (`ao_product_fit.scf_pivots_per_atom`, AO-product fit with no count given)
# for a molecule holding an atom past neon, on every basis; a molecule of
# elements H-Ne keeps ISDF_PIVOT_POINTS_PER_ATOM. Times the weighted atoms
# (`pivot_atoms`). Measured, BHLYP,
# largest S0 force component ISDF-K - DF in Ha/Bohr at 400 / 600 / 800 a
# weighted atom: selenoformaldehyde def2-TZVPP 6.4e-4 / 2.2e-4 / 1.1e-4, CF2S
# def2-TZVPP 3.6e-4 / 1.1e-4 / 1.3e-4, CF2S aug-cc-pVDZ 3.2e-4 / 9.7e-5 /
# 7.0e-5, CF2S aug-cc-pVTZ 9.4e-4 / - / 4.8e-5; CBr2S and thiophosgene sit
# at 1.2e-4 to 1.8e-4 from 400 on (a plateau). The H-O baseline at 400
# (formaldehyde, acetaldehyde, acrolein; def2-TZVPP, aDZ, aTZ) is 2.5e-5 to
# 8.8e-5 in S0, up to 1.2e-4 in S1.
ISDF_SCF_PIVOTS_PER_ATOM_PAST_NEON = 800
# The analog whose row stands in where a heavy element has none: the
# period-3 element of the same group (K Na, Ca Mg, Ga Al ... Kr Ar); the 3d
# metals take Mg's (their 4s^2 valence), a grid no measurement has scored.
ISDF_HEAVY_ANALOG = {'K': 'Na', 'Ca': 'Mg', 'Sc': 'Mg', 'Ti': 'Mg', 'V': 'Mg',
                     'Cr': 'Mg', 'Mn': 'Mg', 'Fe': 'Mg', 'Co': 'Mg', 'Ni': 'Mg',
                     'Cu': 'Mg', 'Zn': 'Mg', 'Ga': 'Al', 'Ge': 'Si', 'As': 'P',
                     'Se': 'S', 'Br': 'Cl', 'Kr': 'Ar'}

# Geometries whose evaluation a surface retains (`gradients.evaluation`): the
# mean field, the forward pass, the roots and, once asked, the force. A walk
# holds its accepted geometry and the trial step beside it, and every later
# question about either -- the record's energy, the ground state there, a
# root-following match -- reads the same SCF and the same roots. Only the
# newest geometry keeps its forward pass whole; the older keeps its roots.
EVALUATION_CACHE_SIZE = 2

# What a mean field along a GEOMETRY OPTIMIZATION is converged to: the energy
# test at its rounding floor, and an orbital gradient whose bias on the force
# (about ten times |g| through the orbital response) is four decades under
# GEOM_OPT_CONV's residual. A quantity that feeds a finite difference
# (a numerical Hessian, a displaced spin-orbit element) keeps
# SCF_DIFFERENTIABLE_GRAD_TOL.
SCF_OPTIMIZATION_CONV_TOL = SCF_ENERGY_CONV_TOL
SCF_OPTIMIZATION_GRAD_TOL = 1e-8

# What the mean field of an S0 Hessian is converged to -- the analytic
# Hessian's density-fitted twin, the displaced forces of a numerical one: the
# run's own orbital-gradient threshold where it is tighter, else this, the
# force ceiling SCF_GRAD_TOL. SCF_DIFFERENTIABLE_GRAD_TOL lies below what DIIS
# reaches on augmented double-zeta bases with density-fitted J and K on XC
# grid 4 (the orbital gradient stalls between 4e-11 and 8e-11, in a continuum
# alike, where the reaction field's re-convergence is then refused), so a
# Hessian held to it could not be taken there at all.
HESSIAN_SCF_GRAD_TOL = SCF_GRAD_TOL

# Atoms in one block of the analytic Hessian's CPHF solve, the unit its
# checkpoint keeps (`gradients.df_hessian_checkpoint`).
HESSIAN_CPHF_BLOCK_ATOMS = 8
# Largest element of the CPHF residual of a block (Ha) before its solution is
# accepted, and the corrections tried to reach it. A correction whose Krylov solve
# runs out of pyscf's cycles is tried once more with the last factor times as many.
HESSIAN_CPHF_RESIDUAL = 1e-6
HESSIAN_CPHF_CORRECTIONS = 5
HESSIAN_CPHF_MORE_CYCLES = 4
# Largest difference of the total energy (Ha) between the mean field a stored
# analytic Hessian was started on and the one converged to resume it.
HESSIAN_RESUME_ENERGY_TOL = 1e-7

# Cycle cap of a production mean field (`photophysics.chain`); the PCM
# re-convergence copies it.
SCF_MAX_CYCLE = 200

# (conv_tol, conv_tol_grad) of a mean field converged only to start another:
# the gas-phase SCF whose density starts the continuum's SCF
# (`distributed_df.scf_prelude`). Only its density is used, and the continuum's
# SCF converges to its own thresholds from it. Measured on CzBN1 (71 atoms,
# LRC-wPBEh/aug-cc-pVDZ, density fitted, XC grid 4, IEF-PCM toluene, 8 ranks):
# the gas SCF takes 9 cycles instead of 43 and the continuum's 37 instead of
# 36, with E0 and S1 within 6e-12 Ha. Without a gas SCF (the continuum's from
# the minimal-basis guess) the continuum's took 43.
SCF_PRELUDE_TOL = (1e-6, 1e-3)

# pyscf's exchange-correlation integration grid level of every production
# Kohn-Sham mean field (`ScfNumerics.xc_grid`). On pyscf's default level 3, LRC-wPBEh
# steps the Kohn-Sham orbital energies by up to 1.2e-7 Ha between geometries
# 2.5e-4 Bohr apart (not E_KS), which G0W0 carries into every quasiparticle
# energy and excitation energy; level 4 is smooth there (third differences of
# eps_QP 1.7e-11 Ha, as level 5's) and costs DMABN/cc-pVDZ +1% per SCF and +6%
# per force, against 2.1e-5 Ha/Bohr and 3.3e-6 Ha off level 5 on level 3,
# 6.5e-6 and 1.3e-7 on level 4. A record written before the field existed
# was on level 3 (`Numerics.from_record`).
XC_GRID_LEVEL = 4
# The level of a record that names none: pyscf's default, which every mean
# field was built on until the field existed.
XC_GRID_LEVEL_UNRECORDED = 3

# How many of the largest |H_ixjy - H_jyix| a refused finite-difference
# Hessian lists, with their atom/axis pairs, in the asymmetry.json it leaves.
HESSIAN_ASYMMETRY_WORST = 10

# A followed state whose best overlap falls below ROOT_FOLLOW_WEIGHT_MIN is
# searched for again among this many times the roots (at most the whole pair
# space); found nowhere, the step is refused rather than continued on another
# state.
ROOT_FOLLOW_RESOLVE_FACTOR = 2

# Orbital-energy separation (Ha) below which neighbouring orbitals count as one
# degenerate block (one separation for both uses). A quasiparticle
# window is widened so it never cuts one, since inside a degenerate subspace a
# single orbital is no smooth function of the geometry. And, at the geometry the
# explicit set is decided at, neighbouring members of the set closer than this
# form a block carrying ONE correction, the mean of its members'
# eps^QP_p - eps_p, frozen with the set -- for true degeneracies only
# (QP_BLOCK_CORRECTION_TOL): orbitals merely close in energy have corrections of
# their own, and averaging them moves each by half their difference
# (formaldehyde/cc-pVDZ HF orbitals 12/13, 4.2e-3 Ha apart, corrections 370 meV
# apart: SOP - AC -188/+185 meV averaged, -3.0/+0.3 meV each on its own).
QP_DEGENERACY_TOL = 1e-4

# A BAR, not a choice: the spread (Ha) of the
# members' own corrections eps^QP_q - eps_q, at the reference geometry, within
# which a QP_DEGENERACY_TOL block is a true degeneracy and shares one
# correction; an accidental near-degeneracy has corrections of its own
# (PXZ-TRZ/aug-cc-pVDZ virtual pairs 1e-4 Ha apart, corrections 30-170 meV
# apart: averaged, SOP T1 moves by -22 meV).
QP_BLOCK_CORRECTION_TOL = 1e-4

# The frozen conventions keyed by orbital identity (`gradients.gwbse.conventions`):
# the least weight an orbital of a displaced geometry must hold in the span of
# the frozen unit (a near-degenerate group, one explicit orbital, or the holes
# and outside orbitals sharing one frozen shift) it is matched to. Between a
# quarter and three quarters mixed with another unit an orbital belongs to
# neither, and its convention is refused, not guessed; with any bar at one half
# two crossing orbitals would only ever swap labels, a step in the surface.
CONVENTION_SPAN_MIN = 0.75

# Kaltak-Klimes-Kresse residual that buys ~0.1 meV on the quasiparticle
# energy. Calibrated on naphthalene/cc-pVDZ at R_Sigma = 486, against the
# ntau -> infinity limit of the space-time HOMO:
#     eta 1.2e-08 -> 1.96 meV     eta 6.0e-10 -> 0.32 meV
#     eta 4.8e-11 -> 0.08 meV     eta 3.7e-12 -> 0.03 meV
# The mapping is empirical -- eta bounds the quadrature, not the self-energy
# it is used to integrate -- so this is a calibrated default, not a bound.
#
# The default of `QuadratureNumerics.tau_target`, the ONE minimax target every
# route sizes an 'auto' tau grid at (`minimax_points_for_accuracy`
# has no second default of its own); the molecular and periodic space-time
# routes read it through `utils.time_frequency`.
DEFAULT_TAU_TARGET = 1e-10

# The loosest residual the time grid of a self-energy continued from the
# imaginary axis is sized at (`continued_tau_target`). Two grids that both meet
# DEFAULT_TAU_TARGET differ by 1e-8 to 7e-7 Ha in the 16 values the fraction
# is fitted to, and the fraction can turn that into tens of meV on the real
# axis; about four more points bring 100 small molecules within 1.2 meV of the
# exact poles, against 26 meV.
CONTINUED_TAU_TARGET = 1e-12

# A continued self-energy is read next to a weak pole of its fraction where one
# of strength below WEAK (Ha) lies within REACH (Ha, in the complex plane) of
# the energy it is read at and its strength over the distance squared, what it
# adds to the slope there, is above SLOPE (`qp_continued.weak_pole`). Such a
# pole is an artefact of the continuation. It moves fast with the nuclei, so
# the force and the density are wrong where the energy hardly is: benzoquinone
# 1B1g, BHLYP, def2-TZVPP, 16 points, where two occupied orbitals cross, a pole
# of 7e-7 Ha at 0.022 Ha (1.5e-3) gives a largest force of 0.196 Ha/Bohr in
# place of 0.010. The bars are not drawn between that point and its neighbours:
# the point before it, 0.0014 Bohr away, is named too (1.05e-3), and its slope
# along the line is 0.0015 Ha off. On the 116 geometries of 12 states tried
# (30000 elements) six elements in two states are named, of strength 7e-7 to
# 6e-6. The satellites of a smooth self-energy that close have 3e-4 and more;
# Z and the pole gate of the near-degenerate pairs speak for those. Weaker
# poles at 0.1 Ha and more add up to 5e-3 and move slowly.
QP_WEAK_POLE_WEAK = 1e-4
QP_WEAK_POLE_REACH = 0.05
QP_WEAK_POLE_SLOPE = 1e-3

# The space-time self-energy's Pade continuation: its points on the
# Gauss-Legendre frequency grid of scale GL_FREQUENCY_SCALE (Ha), which the
# frequency axis of chi0 shares where its size is given explicitly.
DEFAULT_NPADE = 16

GL_FREQUENCY_SCALE = 1.0

# How the frozen scissor beyond the explicit window is shaped
# (`GW.qp_states.OutsideCurve`): 'tiers' lends each orbital the shift of the
# explicit orbital nearest in energy, a constant; 'curve' gives it Delta(eps_p)
# of a natural cubic spline (C2) through energy-binned analytic-continuation
# corrections of every orbital, anchored on the window edge's own root. On
# PXZ-TRZ/aug-cc-pVDZ
# the virtual corrections above the window run from -0.5 to +7.6 eV and the deep
# occupied average -4.6 eV, where the tiers lend -0.70 and -0.03 eV.
OUTSIDE_SCISSOR_MODES = ('tiers', 'curve')

# Where a member of the explicit set goes when the pole condition
# does not admit it at a fresh reference: 'explicit' keeps it in the set on
# the explicit residues (`qp_space_time.fallback_route`); 'outside' moves it
# out of the set to the frozen scissor beyond the window (`outside_scissor`),
# so no member is ever solved on the real axis. On a 50-atom emitter on
# aug-cc-pVDZ in a continuum the explicit route costs about 1-40 h a member;
# the set carried over a run's surfaces leaves the pole condition by 10-30
# orbitals at the window's two edges (reach 1.01-1.2).
QP_BEYOND_REACH_MODES = ('explicit', 'outside')

# The Casida eigensolvers a surface may ask for; 'auto' is the memory rule
# (`LinearResponse.casida.solver_choice`).
BSE_SOLVERS = ('auto', 'dense', 'davidson')

# Unit-vector guesses per requested root. One each is what a diagonal-dominant
# argument suggests, and it silently returns the WRONG STATES whenever the
# smallest orbital-energy differences are degenerate. A unit vector in the
# occupied-virtual pair basis carries a definite pair symmetry and both A and B
# are block diagonal over it, so the Davidson subspace never leaves the irreps
# its guess started in: it converges, to `nroots` roots that are not the lowest
# ones. benzene/cc-pVDZ RPA at nroots=5 puts a degenerate quartet plus half of
# the next degenerate pair in the guess and returns
#     0.483476 0.519125 0.523487 0.570116 0.570117
# against a true lowest five of
#     0.483476 0.519125 0.519134 0.523487 0.553819
# -- with converged True on all five. So `converged` does not catch this; only
# a better-spanning guess does, and the two fixes are independent.
#
# Over-requesting is a heuristic, not a guarantee -- it buys directions in more
# irreps, and nothing here knows which irreps the true lowest roots live in.
# Completing the degenerate set alone is NOT enough (measured: six guesses on
# that benzene case still miss the fifth root); 2x plus completion is. A result
# worth trusting is worth repeating at a raised `guess_factor`.
DAVIDSON_GUESS_FACTOR = 2

# Hartree: the residual of the search for a root below the converged ones of a
# full Casida solve (LinearResponse.davidson._root_below), where conv_tol is
# tighter. Its sign is the answer, and a root it can hide lies closer to the
# top one than this.
DAVIDSON_COUNT_RESIDUAL = 1e-5

# A Marcus-Levich-Jortner rate splits a crossing's reorganization energy
# lambda, taken from the accepting state's energies at the two minima, into the
# Huang-Rhys sum rule sum_k S_k omega_k of the displaced modes and a classical
# remainder lambda - sum_k S_k omega_k. Where the sum rule reaches or exceeds
# the energy-based lambda the harmonic displacement model has failed (a
# torsion projected on Cartesian normal modes inflates S), and the Marcus and
# MLJ rates are refused with both lambdas recorded, never run on a clamped
# remainder. lambda is a difference of two excited-state energies, each
# carrying up to REFREEZE_TOL_MEV of convention drift, so a remainder within
# twice that is not resolved and is refused as well.
RATE_LAMBDA_REMAINDER_MIN_MEV = 2.0 * REFREEZE_TOL_MEV

# Quanta of the effective mode the rate table's Marcus-Levich-Jortner sum
# keeps; the Poisson weight it drops is refused above sqrt(eps) by the rate.
RATE_MLJ_N_MAX = 400

# Default eigenvalue tolerance (Hartree) of an excitation-energy ADC solve
# (`eeADC.solve.solve_ee_adc` and the ADC(2) state model)
EE_ADC_CONV_TOL = 1e-8

# The vertical ee-ADC command line (`eeADC.vertical`): the fold's residual and
# frequency tolerance (Hartree), and its density-fitted SCF's energy and
# gradient tolerances and memory (MB).
EE_ADC_VERTICAL_CONV_TOL = 1e-6
EE_ADC_VERTICAL_SCF_CONV_TOL = 1e-10
EE_ADC_VERTICAL_SCF_CONV_TOL_GRAD = 1e-6
EE_ADC_VERTICAL_MAX_MEMORY_MB = 4000

# The Davidson residual norm of a Dyson-ADC solve with tol=None (`ADC.base`):
# the hand-written operators' and the generated ones'.
ADC_HANDWRITTEN_TOL = 1e-6
ADC_GENERATED_TOL = 1e-8

# FLEX-ADC (`ADC.adc_r_flex`): a resolvent Lanczos grows by FLEX_LANCZOS_BLOCK
# steps, up to FLEX_LANCZOS_MAX_STEPS, until Sigma(w) changes by less than
# FLEX_SIGMA_CF_TOL Hartree over one block; the quasiparticle Newton stops at
# FLEX_QP_NEWTON_TOL Hartree or after FLEX_QP_NEWTON_MAX_ITER steps.
FLEX_LANCZOS_BLOCK = 20
FLEX_LANCZOS_MAX_STEPS = 2000
FLEX_SIGMA_CF_TOL = 1e-10
FLEX_QP_NEWTON_TOL = 1e-8
FLEX_QP_NEWTON_MAX_ITER = 30

# Columns of the identity applied per matmat call when an ISR map is densified
# (`ADC.isr_operator`).
ISR_DENSE_COLUMN_BLOCK = 512

# Elements of one batched spatial trial tensor of the batched ADC apply
# (`ADC.batched_apply`, columns x spatial size): 2**25 doubles = 256 MB, so the
# einsum intermediates, a few times that, stay well inside a task.
ADC_BATCH_ELEMENTS = 2 ** 25

# A channel of up to EE_DBSE2_DENSE_LIMIT singles builds A_eff densely in the
# second-order dynamical BSE pieces (`eeADC.ee_dbse2_pieces`), as the GW
# builder does.
EE_DBSE2_DENSE_LIMIT = 40

# |<S^2> - 3/4| below which an eigenvector of S^2 in a configuration class
# counts as a doublet (`ADC.spin_adapt`).
SPIN_ADAPT_S2_TOL = 1e-8

# |Im omega| above which an EOM-CC eigenvalue is reported as complex (`CC.eom`).
EOM_IMAG_TOL = 1e-6

# Restricted IP/EA-EOM-CCSDT roots (`CC.ccsdt.eom.ip_ea_restricted`): a root is converged when its
# residual norm is below EOM_RESTRICTED_RES_TOL (binding: the eigenvalue error of the non-Hermitian
# problem is about linear in it) and, for the principal (eigenvector-following) root, its eigenvalue
# moves less than EOM_RESTRICTED_EIG_TOL (Ha) within EOM_RESTRICTED_MAX_CYCLE iterations on at most
# EOM_RESTRICTED_MAX_SPACE trial vectors. A Ritz value with |Im| above EOM_RITZ_IMAG_TOL (Ha) is no
# candidate root of the real problem. The defaults of Numerics.ccsdt sector_*, which the solver reads.
EOM_RESTRICTED_RES_TOL = 1e-7
EOM_RESTRICTED_EIG_TOL = 1e-12
EOM_RESTRICTED_MAX_CYCLE = 200
EOM_RESTRICTED_MAX_SPACE = 40
EOM_RITZ_IMAG_TOL = 1e-3
# The restricted lowest-roots Davidson carries EOM_RESTRICTED_EXTRA_ROOTS roots more than asked for:
# a shake-up state far below its own diagonal (H2O/STO-3G EA: a 2p1h root at 1.018 Ha with every
# 2p1h diagonal entry above 1.6 Ha) is otherwise skipped by a Davidson seeded on the lowest diagonal
# (the default of Numerics.ccsdt.eom_extra_roots).
EOM_RESTRICTED_EXTRA_ROOTS = 4
# Iteration cap of the restricted CCSDT ground state behind the restricted sectors
# and of EOMCC's own solve (the default of Numerics.ccsdt.ref_max_cycle).
EOM_GROUND_MAX_ITER = 200
# The spin-orbital and restricted CCSDT ground states, Lambda and the EOM-CCSDT Davidson of the reference family
# (`CC.ccsdt`, Numerics.ccsdt ref_*, lambda_*, density_*, eom_*): a ground state is converged when both its energy
# change and its residual norm are below the tolerance (Ha), Lambda when every block's change |dL| is, within the
# cycle cap, DIIS over the space from cycle CCSDT_REF_DIIS_START on. The ground state of
# EOMCC and of the restricted IP/EA sectors: CCSDT_REF_TOL within EOM_GROUND_MAX_ITER cycles, DIIS over
# CCSDT_REF_DIIS_SPACE (spin-orbital) or CCSDT_REF_RESTRICTED_DIIS_SPACE (restricted) vectors; its Lambda:
# CCSDT_LAMBDA_TOL within CCSDT_LAMBDA_MAX_CYCLE, DIIS over CCSDT_LAMBDA_DIIS_SPACE; the one-particle density
# pipelines: CCSDT_DENSITY_REF_TOL and CCSDT_DENSITY_LAMBDA_TOL within CCSDT_DENSITY_MAX_CYCLE; EOMCC's Davidson:
# CCSDT_EOM_TOL (eigenvalue change, Ha) within CCSDT_EOM_MAX_CYCLE iterations on CCSDT_EOM_MAX_SPACE vectors.
CCSDT_REF_TOL = 1e-10
CCSDT_REF_DIIS_SPACE = 6
CCSDT_REF_RESTRICTED_DIIS_SPACE = 8
CCSDT_REF_DIIS_START = 2
CCSDT_LAMBDA_TOL = 1e-9
CCSDT_LAMBDA_MAX_CYCLE = 200
CCSDT_LAMBDA_DIIS_SPACE = 15
CCSDT_DENSITY_REF_TOL = 1e-9
CCSDT_DENSITY_LAMBDA_TOL = 1e-8
CCSDT_DENSITY_MAX_CYCLE = 300
CCSDT_EOM_TOL = 1e-9
CCSDT_EOM_MAX_CYCLE = 100
CCSDT_EOM_MAX_SPACE = 30
# Guards of the EOM-CCSDT solvers, not choices of a run: a trial vector of norm below EOM_ZERO_NORM is dropped; the
# restricted sectors' Davidson takes a vector as dependent below min(EOM_LINDEP_FLOOR, EOM_LINDEP_FRACTION x
# residual tol^2); left and right roots are paired (`CC.ccsdt.eom.eom._pair_left_right`) in clusters of eigenvalues
# within EOM_PAIR_CLUSTER_TOL (Ha), a left root matched to a right one within EOM_PAIR_MATCH_TOL (Ha), and a
# cluster's overlap matrix is of full rank above EOM_PAIR_RANK_TOL.
EOM_ZERO_NORM = 1e-10
EOM_LINDEP_FLOOR = 1e-14
EOM_LINDEP_FRACTION = 1e-2
EOM_PAIR_CLUSTER_TOL = 1e-6
EOM_PAIR_MATCH_TOL = 1e-5
EOM_PAIR_RANK_TOL = 1e-8
# The shift that keeps a Davidson preconditioner 1 / (w - diagonal + shift) finite where w meets a diagonal entry
# (the DF CC3 model, the folded Davidson, EOMCC): a guard, the same in every solve.
PRECONDITIONER_SHIFT = 1e-12
# Device realization of the restricted IP/EA-EOM-CCSDT matvec (`CC.ccsdt.eom.ip_ea_device`): one unpacked T3 block
# holds at most EOM_DEVICE_T3_BLOCK_ELEMS elements (nvir^3 x occupied block); contractions above
# EOM_DEVICE_SPLIT_MIN_FLOPS are shared over the ranks; same-spin <pq||rs> blocks up to EOM_DEVICE_ANTI_CACHE_ELEMS
# elements are kept, larger ones (vvvv) rebuilt per use.
EOM_DEVICE_T3_BLOCK_ELEMS = 2 ** 27
EOM_DEVICE_SPLIT_MIN_FLOPS = 2e10
EOM_DEVICE_ANTI_CACHE_ELEMS = 2 ** 28
# Sliced EA-EOM-CCSDT (`CC.ccsdt.eom.ea_sliced`): one unpacked 3p2h slab chunk holds at most
# EOM_SLICED_R3_CHUNK_ELEMS elements (0.5 GB); on a device, intermediates above EOM_SLICED_HOST_INTER_ELEMS
# elements are kept in pinned host memory and copied to the device at each use.
EOM_SLICED_R3_CHUNK_ELEMS = 2 ** 26
EOM_SLICED_HOST_INTER_ELEMS = 2 ** 26
# Unpacked 3p2h spin blocks the whole-vector EA device sector holds at once (three of the trial vector, three of its
# sigma): the IP/EA driver (`CC.drivers.ip_ea`) refuses it when that many nv^3 no^2 float64 blocks exceed what the
# device can still give, and names Numerics.ccsdt.ea_sliced.
EOM_DEVICE_EA_DENSE_BLOCKS = 6
# Closed-shell CCSDT ground state on an array module (`CC.ccsdt.ground.device`, pyscf's RCCSDT): converged when the
# energy change is below RCCSDT_DEVICE_ENERGY_TOL (Ha) and the norm of the amplitude update below
# RCCSDT_DEVICE_NORMT_TOL, within RCCSDT_DEVICE_MAX_CYCLE iterations; DIIS over RCCSDT_DEVICE_DIIS_SPACE vectors,
# history in host memory, moved in chunks of RCCSDT_DEVICE_DIIS_CHUNK elements; the row-local R3 steps work on
# RCCSDT_DEVICE_ROW_CHUNK occupied triples at a time; the T1 dressing of <pq|rs> holds one block of at most
# RCCSDT_DEVICE_ERI_BLOCK_BYTES.
RCCSDT_DEVICE_ENERGY_TOL = 1e-9
RCCSDT_DEVICE_NORMT_TOL = 1e-6
RCCSDT_DEVICE_MAX_CYCLE = 100
RCCSDT_DEVICE_DIIS_SPACE = 6
RCCSDT_DEVICE_DIIS_CHUNK = 2 ** 26
RCCSDT_DEVICE_ROW_CHUNK = 16
RCCSDT_DEVICE_ERI_BLOCK_BYTES = 2e9
# T3 rows split over ranks: one occupied block size for every loop nest of the R3 build (its output blocks have one
# owner rank each), when the settings name none. 2, not pyscf's 4: the oovv loop holds blocks of nocc * b^2 * nvir^3
# numbers on every device (18 GB at nocc 20, nvir 192 with b = 4), for twice the T3 reads of b = 4.
RCCSDT_DEVICE_SPLIT_BLKSIZE = 2
# storage dtypes of the packed T3 and R3 (every operation on them in float64)
RCCSDT_DEVICE_T3_DTYPES = ('float64', 'float32')
# where the closed-shell IP/EA-EOM-CCSDT of the IP/EA driver runs (Numerics.ccsdt.device)
CCSDT_DEVICES = ('cpu', 'gpu')

# GB of MP1 amplitudes (one spin channel, this rank's occupied tiles) that the
# folded ADC(2) operator keeps for the second-order singles block instead of
# rebuilding (kc|ld) in every product; tiles past it are rebuilt each time.
EE_RI_AMPLITUDE_CACHE_GB = 32.0
# The share of a GPU's free memory the folded ADC(2) product on the device
# (`eeADC.ee_ri_fold_device`) plans for: its resident factors, one tile's working
# set and Gam per frequency; the rest is left to the BLAS workspace and the
# memory pool's rounding. An operator that does not fit it is refused.
EE_RI_DEVICE_FREE_FRACTION = 0.9

# Auxiliary functions per chunk of the exchange terms of one folded ADC(2)
# product (`eeADC.ee_ri_fold`), the chunks dealt over the MPI ranks and summed
# in chunk order; never set by the rank count, so neither are the bits.
EE_RI_EXCHANGE_CHUNK = 128
# (chunk, nv, nv) arrays alive in one exchange chunk of a folded product
EE_RI_EXCHANGE_ARRAYS = 3
# (kt, nv, no, nv) arrays alive in one occupied tile of a folded product
EE_RI_FOLD_TILE_ARRAYS = 5
# ... in one occupied tile of the RI transition densities
# (`eeADC.ee_ri_transition`) besides the two doubles of every root, in one of
# their virtual tiles, and in one tile of their ground row's second-order pass
EE_RI_TRANSITION_TILE_ARRAYS = 6
EE_RI_TRANSITION_VIRT_TILE_ARRAYS = 6
EE_RI_TRANSITION_GROUND_TILE_ARRAYS = 16

# The configuration-dependent part of the folded doubles' diagonal, for the
# block solver's seeds: a configuration (i, a) is pulled down by the
# relaxation of its particle, sum_cld (ac|ld)^2 / (w + e_i + e_l - e_c - e_d),
# and of its hole, sum_kld (ki|ld)^2 / (w - e_a + e_k + e_l - e_d). The weights
# are fitted to the exact diagonal of small molecules, singlets and triplets:
# exchange cancels most of the particle term, the hole term holds its weight.
EE_RI_FOLD_DIAG_PARTICLE = 0.5
EE_RI_FOLD_DIAG_HOLE = 1.5
# 1/x = sum_j W_j exp(-t_j x) by the trapezoid rule in ln t (step below, error
# ~exp(-pi^2 / step)), for x from EE_RI_FOLD_DIAG_GAP Hartree to the largest
# doubles energy: the small-t tail is cut where it holds EE_RI_FOLD_DIAG_TAIL
# of 1/x at the largest x, the large-t end where exp(-t x) at the smallest x
# has fallen to exp(-EE_RI_FOLD_DIAG_EXPONENT)
EE_RI_FOLD_DIAG_STEP = 0.75
EE_RI_FOLD_DIAG_GAP = 1e-2
EE_RI_FOLD_DIAG_TAIL = 1e-4
EE_RI_FOLD_DIAG_EXPONENT = 30.0

# The block solver of the folded ADC(2) roots (`eeADC.ee_fold`, method
# 'block'): each trial vector's folded doubles are made at Chebyshev
# frequencies spanning the roots, and A_eff(w) between them is their Lagrange
# interpolant. For a doubles pole D above the window the interpolant's
# relative error is |node_poly(w) / node_poly(D)| <= 2 (h/2)^p / (d - h)^p
# (h the window's half-width, d the distance of its centre to min D); the
# node count is the smallest that puts this times the fold |y A_fold y| under
# EE_FOLD_BLOCK_NODE_TARGET times tol_omega, the fold taken as
# EE_FOLD_BLOCK_FOLD_BOUND times the largest of the start vectors'. The bound
# puts all doubles weight at min D and lies far above the actual error, so the
# target is tol_omega itself; only an exact product at a root's own frequency
# converges it, and that product sees any shortfall.
EE_FOLD_BLOCK_FOLD_BOUND = 2.0
EE_FOLD_BLOCK_NODE_TARGET = 1.0
EE_FOLD_BLOCK_MAX_NODES = 12
# Hartree added on both sides of the roots' first estimates to make the window
EE_FOLD_BLOCK_MARGIN = 1e-2
# Ritz pairs carried above nroots, so the highest asked root is not the edge
EE_FOLD_BLOCK_BUFFER = 2
# residual to which a cold block start solves A_eff at one frequency from the
# seeds before the block (one product per vector): only the states, not the roots
EE_FOLD_BLOCK_AEFF_SEED_RESIDUAL = 1e-2
# times the window may move to roots that left it, each a restart
EE_FOLD_BLOCK_MAX_MOVES = 3
# block iterations before the unconverged roots go to the per-root Newton
EE_FOLD_BLOCK_MAX_ITER = 60
# fraction of tol_residual the subspace model converges to; the rest is left
# to the interpolation error that the exact product at the root sees
EE_FOLD_BLOCK_MODEL_RESIDUAL = 0.5
# A root's error goes as |r|^2 / delta, delta its distance to the eigenvalues
# outside the subspace; the RI driver asks residual sqrt(tol_omega delta) of
# the roots with this delta (Hartree), so their error stays under tol_omega
EE_FOLD_RESIDUAL_GAP = 0.1
# window half-widths beyond the nodes within which a model root is sought
EE_FOLD_BLOCK_BRACKET = 3.0
# norm below which an orthogonalized correction adds nothing to the subspace
EE_FOLD_BLOCK_LINDEP = 1e-10
# Newton/bisection on a model root: steps, and the relative step that ends it
EE_FOLD_MODEL_ROOT_MAX_ITER = 100
EE_FOLD_MODEL_ROOT_STEP = 1e-15

# Herzberg-Teller dipole derivatives (`properties.herzberg_teller`).
# Dimensionless normal-coordinate step of the central difference of the
# transition dipole: Q_k = q_k sqrt(omega_k), so 0.05 is a twentieth of the
# zero-point amplitude 1/sqrt(2) of every mode alike.
HT_FD_STEP = 0.05
# Floor, relative to the largest |mu| at the stencil, below which the
# even/odd test of `dipole_derivative` does not judge a mode: a mode along
# which the dipole does not change at all has nothing to get wrong.
HT_PHASE_FLOOR = 1e-6
# Hartree. Reference roots this close to the followed one are matched with
# it as one subspace by `PhaseTrackedDipole`: over an HT_FD_STEP displacement
# two roots closer than ~27 meV can exchange character, and only their span
# is the same at both geometries.
HT_DEGENERACY_WINDOW = 1e-3

# The Franck-Condon rows (multimode Condon and Herzberg-Teller) share one
# density built from the S1-T1 displacement, whose harmonic reorganization is
# the sum rule sum_k S_k omega_k. A crossing's FC rows are refused when that
# sum rule and the crossing's energy-based lambda (its accepting state's, the
# one the Marcus rows use) differ by more than this factor either way: the
# displacement model then does not describe the crossing. The bar catches a
# failed model (a Cartesian projection of a torsion is off by 3-15x), not a
# quantitative one: in the inverted region a 30% change of lambda already
# moves the classical rate by orders of magnitude.
RATE_FC_LAMBDA_RATIO_MAX = 2.0

# Thermal reach of the state manifold in the rate table, in k_B T: every
# initial state within this of the lowest one at its minimum is Boltzmann
# populated, and every final state up to this above the higher of the initial
# and the lowest final state is a channel (exp(-10) = 4.5e-5).
RATE_THERMAL_WINDOW_KT = 10.0

# How many promoting modes the rate table names for each vibronically
# promoted rate (the Herzberg-Teller part of ISC and RISC, internal
# conversion), largest part first: what a reader needs to see why it runs.
RATE_PROMOTING_MODES_SHOWN = 3

# The largest imaginary frequency, cm^-1, a declared excited-state Hessian may
# carry and still be read as a minimum, at its modulus: one soft rotor or
# torsion (a methyl group, a twisted donor) whose harmonic curvature is noise.
# A larger one, or two, is not a minimum and refuses the file.
HESSIAN_SOFT_IMAGINARY_MAX_CM = 50.0

# A normal mode is imaginary (`vibronic.imaginary_modes`) when its eigenvalue
# of the projected, mass-weighted Hessian, omega |omega|, lies below
# -IMAGINARY_MODE_ZERO_REL times the largest eigenvalue's modulus. A smaller
# one is a numerical zero: an internal motion with no restoring force at all
# (a planar molecule's out-of-plane motion under stretching springs alone),
# whose sign the eigensolver's rounding picks: formaldehyde under the tests'
# spring Hessian has it at -1.2e-16 of the largest eigenvalue (-5.7e-5 cm^-1,
# its internal curvature +2.6e-16 Ha/Bohr^2). The bar treats |omega| below
# 1e-4 of the highest frequency (0.5 cm^-1 under a 5100 cm^-1 mode) as zero,
# far under the noise of a finite-difference Hessian, whose soft modes stay
# imaginary and refused.
IMAGINARY_MODE_ZERO_REL = 1e-8

# meV: how far the zero-point difference ZPE(S1) - ZPE(T1) of time-dependent
# DFT Hessians at their own minima lay from GW-BSE's on DMABN, whose T1 low
# modes disagree between the two; stated with every rate on such T1 modes.
TDDFT_T1_ZPE_UNCERTAINTY_MEV = 12.0

# A Duschinsky Franck-Condon density is a real-time integral (no contour
# shift), whose roundoff floor sits near eps times the band's peak density
# 1/sqrt(2 pi variance). A rate density below this fraction of that peak is
# not resolved: it is kept, warned about (`FCDensityAtRoundoff`) and named in
# the rate chain's numerical flags. 1e-13 is about 450 eps.
RATE_FC_DENSITY_FLOOR_REL = 1e-13

# The Duschinsky guard (`properties.duschinsky.duschinsky_guard`): a pair of
# Hessians and a displacement whose harmonic Duschinsky model does not
# describe the crossing is refused, not run. Three tests per direction:
# - mixing: a soft mode (below DUSCHINSKY_SOFT_MODE_CM, a torsion or a ring
#   pucker) of the initial state may put at most
#   DUSCHINSKY_SOFT_STIFF_WEIGHT_MAX of its J^2 weight on the final state's
#   stiff modes (above
#   DUSCHINSKY_STIFF_MODE_CM, the skeletal and C-H stretches). A rectilinear J
#   between two minima a large torsion apart turns the torsion into the
#   stretches (0.21 on 4-(dimethylamino)benzonitrile S1/T1, TDA-wB97X-D3/
#   def2-SVP). A soft mode at 10 cm^-1 with 1% of its weight on a 3000 cm^-1
#   stretch adds ~12 eV to the band's first moment at 300 K.
# - sum rule: the model's reorganization of the accepting state, K^T W_f^2 K/2,
#   against the accepting state's energy difference between the two minima,
#   within RATE_FC_LAMBDA_RATIO_MAX either way (`photophysics.rates`).
# - first moment: the band's mean vibrational energy <x> (closed form) less
#   the zero-point difference is lambda plus the distortion energy of the
#   frequency change and rotation, sum J_lk^2 (w_f,l - w_i,k)^2 / 4 w_i,k at
#   T = 0. It must lie within DUSCHINSKY_FIRST_MOMENT_RATIO_MAX of the energy
#   lambda either way, so the band is centred near the adiabatic gap plus
#   lambda. The rectilinear model of 4-(dimethylamino)benzonitrile S1/T1
#   puts the distortion energy at 46 eV at 300 K (lambda 0.45 eV).
DUSCHINSKY_SOFT_MODE_CM = 200.0
DUSCHINSKY_STIFF_MODE_CM = 1000.0
DUSCHINSKY_SOFT_STIFF_WEIGHT_MAX = 1e-2
DUSCHINSKY_FIRST_MOMENT_RATIO_MAX = 2.0
# A curvilinear Duschinsky matrix (`properties.curvilinear.
# curvilinear_duschinsky`) is not orthogonal: its singular values measure how
# far the two states' linearizations of the internals disagree (0.70..1.43 for
# 4-(dimethylamino)benzonitrile S1/T1, 0.89..1.12 for ethane with a methyl
# turned by 60 degrees). One outside [bar, 1/bar] is refused: the two minima
# are too far apart for a linear map between their normal coordinates.
DUSCHINSKY_CURVILINEAR_SV_MIN = 0.5
# Modes of the Duschinsky bath below this many cm^-1 are taken out of the
# quantum correlation function and treated as one classical, frequency-
# unchanged displaced block (`properties.duschinsky.split_soft_modes`): their
# reorganization joins the classical broadening, as the low-frequency modes of
# Ulstrup and Jortner, J. Chem. Phys. 63, 4358 (1975) and Jortner, J. Chem.
# Phys. 64, 4860 (1976). Two reasons fix the value. (1) Classical: at 300 K
# (kT = 208.5 cm^-1) a mode at 100 cm^-1 is at kT/2, where the quantum
# correction to its thermal energy, (hbar w / kT)^2 / 12, is 2%. (2) Not
# harmonic: torsions and pyramidalizations below ~100 cm^-1 have barriers
# within a few kT and thermal amplitudes sqrt(kT) / w of tens of degrees, so
# their harmonic frequency CHANGE between two states (a T1 mode at 10 cm^-1
# becoming an S1 mode at 90 cm^-1 in 4-(dimethylamino)benzonitrile, ~1 eV
# of harmonic thermal energy at 300 K) is not data. On that molecule the RISC
# band's first moment less the zero-point shift is 0.76 / 0.53 / 0.52 eV at
# 50 / 100 / 200 cm^-1 (lambda 0.45 eV; 2.21 eV with no classical block). The
# bar is for room temperature: at 77 K (kT = 53.5 cm^-1) a 100 cm^-1 mode is
# not classical and the cutoff is the caller's to lower.
DUSCHINSKY_CLASSICAL_BELOW_CM = 100.0
# The first two cumulants of a Duschinsky band are read off ln G at two short
# times (Richardson, `properties.duschinsky.cumulants_of`). The first step is
# a fixed fraction of the slowest period; a wide band needs a shorter one (its
# expansion parameter is h sqrt(kappa_2), not h omega_min: 4-(dimethylamino)
# benzonitrile's rectilinear RISC band, kappa_1 46.7 eV, reads 4.2 eV at the
# first step). The step is halved until the estimates at h and h/2 agree:
# kappa_1 to this fraction of sqrt(kappa_2), kappa_2 to this fraction of
# itself. A band that agrees at the first step keeps its bits. The bar sits
# above the roundoff of kappa_2, which grows as 1/h^2 (7.6e-8 between the
# first two steps of a narrow 800-3050 cm^-1 band), and far below what the
# grid and the roundoff floor of the rate chain need.
DUSCHINSKY_CUMULANT_TOL = 1e-6
# Halvings of the cumulant step before the estimate is refused.
DUSCHINSKY_CUMULANT_MAX_HALVINGS = 40

# The classical reorganization energies, eV, the effective-mode literature
# assumes instead of computing one (the last rung of the rate chain's
# ablation ladder, `photophysics.rate_chain.ablation_ladder`).
RATE_ASSUMED_LAMBDAS_EV = (0.1, 0.2)

# Coupling-to-gap ratio r of a second-order spin-vibronic path above which the
# rate chain mixes the path state in exactly (the diabatic two-state model)
# rather than to first order: the exact thermal weight of the path state falls
# below second order's r^2 by about 9 r^2, 8% at 0.1
# (`spin_vibronic.mixed_weight`).
RATE_MIXING_RATIO_MAX = 0.1

# Curvilinear displacements (`properties.curvilinear`): a valence angle
# above this many degrees is linear and neither it nor a dihedral through it is
# a primitive (both are undefined at 180 degrees); the directions they would
# span are carried by the Cartesian displacement instead.
CURVILINEAR_LINEAR_ANGLE_DEG = 175.0
# Relative singular-value cut of the mass-weighted Wilson B matrix's
# pseudo-inverse. Its redundant and rigid-body singular values are zero to
# round-off and the smallest physical one is ~1e-2 of the largest, planar
# atoms included (their out-of-plane motion is measured on the
# umbrellas of `Primitives`, to first order).
CURVILINEAR_PINV_RCOND = 1e-8
# An atom with four or more bonds is planar where no unit bond vector has a
# larger out-of-plane component than this (0.25: 14 degrees; at least 0.58 for a
# tetrahedral atom). It gets an umbrella in place of its valence angles, which
# change only to second order when it leaves the plane.
CURVILINEAR_PLANAR_CENTRE = 0.25

# Derivative couplings (`gradients.gwbse.derivative_coupling`): two roots closer
# than this (Hartree) have no well-defined pair of eigenvectors, and the
# amplitude term divides by their gap. Refused, as `DIABAT_GAP_MIN` refuses a
# diabat with a neighbour this close.
COUPLING_GAP_MIN = 1e-4
# The amplitude response of a bilinear element between two Casida roots
# (gradients.gwbse.element_derivative): preconditioned conjugate gradients on the
# complement of the roots a solve holds, run to a residual of ELEMENT_RESPONSE_TOL
# times the projected right-hand side's norm in at most ELEMENT_RESPONSE_MAX_ITER
# steps; the preconditioner divides by |d - omega|, d the pair diagonal, floored at
# ELEMENT_RESPONSE_PRECONDITIONER_FLOOR Hartree where omega crosses a pair energy.
ELEMENT_RESPONSE_TOL = 1e-10
ELEMENT_RESPONSE_MAX_ITER = 500
ELEMENT_RESPONSE_PRECONDITIONER_FLOOR = 5e-2
# The one-shot state-specific force (gradients.gwbse.one_shot_force): the weight
# |V_mn / (Omega_m - Omega_n)| with which the medium mixes another root into the
# state, to first order, above which the force is flagged
# 'one_shot_state_mixing': the energy leaves that mixing out, an error of about
# weight^2 times the gap, a tenth of the gap here.
ONE_SHOT_MIXING_MAX = 0.3

# Vibronic and rate models (`properties.vibronic`, `rates`, `spin_vibronic`):
# every normal mode they read must be a vibration at least this many cm^-1.
# An imaginary mode is a saddle, which has no Franck-Condon density of
# states; a mode below the floor is a rigid-body remnant or a flat direction,
# whose Huang-Rhys factor g^2 / (2 omega^3) has no bound.
VIBRONIC_MODE_FLOOR_CM = 1.0

# The per-root Newton, its seeds and its count check (`eeADC.ee_fold`)
# Hartree: seeds spread by at most this are one level
EE_FOLD_DEGENERATE = 1e-8
# tight seeds: Ritz error |r|^2/gap far below EE_FOLD_DEGENERATE
EE_FOLD_SEED_RESIDUAL = 1e-9
# seeds of M: they only place the seed frequency
EE_FOLD_M_SEED_RESIDUAL = 1e-3
# seeds of A_eff at the seed frequency
EE_FOLD_AEFF_SEED_RESIDUAL = 1e-4
# Hartree: seeds closer than this are re-solved tight
EE_FOLD_SEED_SPLIT = 1e-5
# loosest residual of a Newton step's eigensolve
EE_FOLD_INNER_CAP = 1e-3
# its residual: this times the previous |lambda - omega|
EE_FOLD_INNER_RATIO = 0.1
# Hartree: the count check's correction r / (d - e + shift)
EE_FOLD_CHECK_SHIFT = 0.1
# the count check decides mu against a window, no tighter
EE_FOLD_CHECK_RESIDUAL = 1e-4
# unit vectors on the lowest lifted diagonal beside the random one
EE_FOLD_CHECK_SEEDS = 8
# a state model's warm solves: every this many runs the check's random-vector
# walk as cold (solve_folded full_check), so a crossing state the fold model
# misses is caught within this many calls
EE_FOLD_FULL_CHECK_EVERY = 5
# relative norm left off a span below which a start vector is in it
EE_FOLD_SPAN = 1e-8
# full-vector overlap above which two roots are one
EE_FOLD_DUPLICATE = 0.5
# rounds of the count check before it warns
EE_FOLD_COUNT_ROUNDS = 3
# seconds: an eigensolve reports at most this often meanwhile
EE_FOLD_HEARTBEAT = 600.0
# Hartree: a root this far from the centre rebuilds the images
EE_FOLD_RECENTRE = 0.01
# roots past nroots the Davidson may follow and seeds whole
EE_FOLD_FOLLOW = 2

# The tiled nuclear force of a density-fitted correlated energy
# (`gradients.df_correlation_force_tiled`): GB of one unit of the
# derivative-integral pass (an AO shell block against an auxiliary chunk, a
# few (n_aux_chunk, nao, n_block) arrays), and the auxiliary functions per
# chunk of that pass and of the JK fit's exchange intermediates. Both fix the
# summation order, so neither is ever set by the rank count.
DF_FORCE_BLOCK_GB = 1.0
DF_FORCE_AUX_CHUNK = 256
# Auxiliary functions per block of the orbital-response kernel's J and K
# (Base.pyscf.cphf.ResponseKernel): the blocks are dealt over the
# ranks and summed in block order, so the block, never the rank count, fixes
# the bits.
SCF_KERNEL_AUX_BLOCK = 128
# Device memory (GB) the orbital-response kernel keeps its auxiliary blocks and
# their occupied half-transforms in while it runs on a device; blocks beyond it
# are sent again on every call. Per rank.
SCF_KERNEL_DEVICE_GB = 40.0
# Basis functions above which the ADC(2)/MP2 state models take the tiled force
# instead of the dense reference (every MO factor and doubles tensor whole).
EE_FORCE_DENSE_MAX_NAO = 150
# Residual (Hartree) to which a root is converged before its force: the force
# is first order in the singles vector's error, the energy second.
EE_FORCE_ROOT_RESIDUAL = 1e-11

# Self-consistent solvation loop (src.environments.solvation_loop)
# largest change of an induced charge between cycles (e)
SOLVATION_LOOP_TOL_Q = 1e-7
# change of the free energy G between cycles (Hartree)
SOLVATION_LOOP_TOL_ENERGY = 1e-8
# cycle cap of one loop
SOLVATION_LOOP_MAX_CYCLE = 30
# Hartree: converged loops of one state from different start charges whose G
# spread more than this are two self-consistent solutions (warned, flagged
# 'solvation_starts_disagree'); far above the loop's own tol_energy, far below
# the tens of meV between two such solutions
LOOP_START_SPREAD = 1e-5
# vectors kept by the DIIS extrapolation of the charges
SOLVATION_LOOP_DIIS_SPACE = 8
# A loop that cannot converge inside its cycle cap stops before it: over its
# last SOLVATION_LOOP_STALL_CYCLES cycles (since its surface was last rebuilt)
# its smallest max|dq| does not fall, or falls at a rate that reaches the
# loop's charge tolerance only after the cap (`solvation_loop.loop_stalled`).
# A scheme-B loop near a 1e-9 e tolerance creeps at 0.8 a cycle (water in
# toluene) and is let run; one held by a discontinuous map (two orbitals
# trading a slot at a tie) does not fall at all, and each of its cycles is a
# GW-BSE evaluation.
SOLVATION_LOOP_STALL_CYCLES = 8
# A loop that stalls so under DIIS goes on with damped steps, q + this times
# (q_new - q), in a fresh DIIS (the old steps dropped), to its cap; it stops unconverged only where it
# stalls again. Half a step takes the oscillation DIIS cycles on (a map
# whose answer overshoots, eigenvalue near -1) to zero and keeps a
# contracting map contracting.
SOLVATION_LOOP_DAMPING = 0.5
# The response of a ground state's solvation loop to a fixed operator h,
# Tr[h dD_0/dR] (src.environments.solvation_loop.loop_response_by_difference,
# any ground state without an analytic response), is the five-point
# difference in lambda of the force of G_eq(S0) with lambda h added to the
# core Hamiltonian, at +-lambda and +-2 lambda, lambda set so that
# max |lambda h| is this (Ha). Water cc-pVDZ in toluene, HF S0 against its
# analytic response: the central difference misses by 3.2e-6 at 1e-3 and
# 8.1e-7 at 5e-4 (relative 5e-5, 1.2e-5, falling as lambda^2), the
# five-point at 5e-4 by 1.6e-9. The loops' residual enters divided by it.
LOOP_RESPONSE_FIELD_STEP = 5e-4
# a walk's G_eq at its minimum and the vertical's at the same geometry, each
# on its own frozen conventions, differing by more than this many loop
# tol_energy is flagged in the photophysics record (walk_vs_vertical_flag)
WALK_VERTICAL_G_FLAG_FACTOR = 10
# The photophysics drivers' loop tolerances (`python -m src.photophysics
# solvated` and the stage pipeline's scheme B, --loop-tol-q / --loop-tol-energy):
# a force of G_eq differenced against its energy at 1e-8 Ha/Bohr needs G to
# 1e-11 Ha
PHOTOPHYSICS_LOOP_TOL_Q = 1e-9
PHOTOPHYSICS_LOOP_TOL_ENERGY = 1e-11
# A walk's loop tied to its gradient (--loop-tolerance gradient-tied,
# SolventNumerics.loop_force_fraction): it stops once its estimated force
# error is at most this fraction of the current gradient.
LOOP_FORCE_FRACTION = 1.0 / 3.0
# A loop tied to its gradient stops only at a cycle whose largest charge change
# max|dq| is at most this (e): its G then lies within ~1e-7 Ha of the loop
# converged from the same start. On the DMABN S1 walk in toluene
# (aug-cc-pVDZ, GW-BSE) an early stop at max|dq| 3.5e-5 / 9.5e-5 / 2.0e-4 /
# 7.9e-4 left G 1.2e-7 / 3.1e-7 / 1.2e-6 / 2.85e-5 Ha above the converged
# loop's, the last the fixed offset the walk stalled on.
LOOP_TIED_Q_FLOOR = 5e-5
# On a surface frozen before, S0's loop only gives the state's loop its start
# charges on the sites the cavity gained: it stops at the first cycle whose
# largest charge change max|dq| is at most this (e). The state's loop moves
# these charges again and ends on its own criterion. S0 of four emitters
# (aug-cc-pVDZ, dRPA, toluene and two hosts) gets there in its second cycle,
# where 1e-9 e takes six.
LOOP_FILL_Q = 1e-4
# The state solvers a solvation loop drives (an ADC state's roots, the BSE's)
# converge their residual to this fraction of the loop's charge tolerance
# loop_tol_q (`Numerics.solved_for_the_loop`): the charges answer the state's
# density, whose error is linear in the roots' residual, so a looser solve
# leaves the charges moving above loop_tol_q with G long converged.
LOOP_SOLVER_TOL_FRACTION = 0.1
# A solvation loop whose largest charge change grows on two consecutive cycles
# above this (e) diverges under DIIS: it goes on with damped steps at once
# (`solvation_loop.loop_diverging`). Nitropyridine N-oxide's S2 in water
# (cc-pVTZ, GW-BSE) went 2.8e-4 -> 4.7e-4 -> 9.2e-4 under DIIS before its
# state broke (an imaginary Casida root); on 170 converged loops of the same
# solvation set and an emitter's walk, consecutive rises occur only below
# 2e-6 (noise and soft directions), which this leaves alone.
SOLVATION_LOOP_DIVERGENCE_Q = 1e-5
# Hartree: the first cycles of a vertical's two loops of one state, its
# equilibrium loop from S0's equilibrium charges and its non-equilibrium loop
# (whose first cycle stands in the same charges), on the same surface agree to
# the SCF's noise (para-nitroaniline S2 in water: 8e-11); a non-equilibrium
# loop that starts on a surface the equilibrium loop rebuilt in the state's own
# charges started 1.05e-2 lower. Above this the vertical warns
# (`solvation_loop.vertical_energies`).
VERTICAL_LOOPS_START_AGREE = 1e-6
# The share of the followed exciton (sum of X^2 + Y^2 over an orbital's row or
# column) at which a contested quasiparticle -- its branch flipped or lost at
# the geometry -- makes the relaxed density of a solvation loop's state rest on
# it (`gwbse.state_model.contested_density`): benzene-TCNE's bright CT state in
# water (cc-pVDZ, G0W0-BSE) built its charges on QP 49/50 (Z 0.61, the largest
# weight on another root) and dropped 0.94 eV in one cycle.
LOOP_DENSITY_CONTESTED_QP_WEIGHT = 0.01
# A solvation loop whose energy alone is taken (the vertical energies') and
# whose G has settled stops there: |dG| below
# max(loop_tol_energy, LOOP_SETTLED_SCF_FACTOR x the SCF's conv_tol) on two
# consecutive cycles and max|dq| below LOOP_SETTLED_Q_FACTOR x loop_tol_q; a
# loop whose force or density is taken runs to its tolerances.
# G is stationary in the charges, so their last decade moves it at second
# order; at loop_tol_q 1e-9 the state's own SCF (conv_tol 1e-10) leaves G
# jittering by 1-3e-10 Ha and max|dq| creeping at 1-5e-9 for up to ten more
# cycles. On 113 GW-BSE equilibrium loops of the Duchemin-Jacquemin-Blase
# solvation set (acrolein, nitropyridine N-oxide, para-nitroaniline in water
# and benzene, cc-pVDZ and cc-pVTZ) the rule ends 40 loops 1-11 cycles sooner
# (111 of 720 cycles) with G at most 1.3e-10 Ha from the loop run to the
# tolerances.
LOOP_SETTLED_SCF_FACTOR = 3.0
LOOP_SETTLED_Q_FACTOR = 10.0
# Held slow charges (e, summed) a displaced cavity may lose with sites it no
# longer has before the loss is flagged (`solvation_loop.carried_slow`). A site
# leaves the cavity where its switching function reaches zero, and its charge
# goes with its area, so a finite-difference step drops next to nothing.
HELD_SLOW_LOST_Q = 1e-6
# Largest distance (Bohr) of an atom of an external Hessian file's geometry
# from R0 (`photophysics.stages.ground_modes`): the file prints its
# coordinates to 1e-6 Bohr
EXTERNAL_HESSIAN_GEOMETRY_TOL_BOHR = 1e-5
# Loosest orbital gradient (pyscf conv_tol_grad) a state model's SCF may be
# converged to (src.gradients.state_models): the relaxed density and the
# Hellmann-Feynman force assume stationary orbitals, and both are first order
# in the orbital gradient -- the one ceiling SCF_GRAD_TOL. pyscf's default,
# sqrt(conv_tol), is refused.
STATE_MODEL_SCF_GRAD_TOL = SCF_GRAD_TOL
# Largest max |dm - dm^T| / max(1, max |dm|) of an AO density whose PCM force
# is taken (src.environments.pcm_derivatives.potential_integral_gradient, which
# differentiates the first AO index only and doubles it): a symmetric density
# built in floating point stays some 1e-15 off; a transition density that
# was never symmetrized is off at order 1.
PCM_FORCE_DENSITY_SYMMETRY_TOL = 1e-10
# Norm of the difference below which a PCM object's cached density (and its
# charges) is reused for a force (pcm_derivatives.potential_integral_gradient)
PCM_DM_CACHE_TOL = 1e-10
# The fewest tiles the continuum's surface potential is cut into once it needs
# more than one (src.environments.pcm_factorization.cavity_tiles), whatever the
# rank count:
# the tiles are a function of the cavity and the basis alone, so the reaction
# field is the same bits at every rank count, and up to this many ranks share
# its integrals in a cycle.
PCM_CAVITY_MIN_TILES = 32
# The largest block (GB) of a cavity grid's three-centre integrals, (comp, nao,
# nao, nk) (src.environments.pcm_derivatives.cavity_blocks): every rank holds one
# at a time, in the SCF's surface potential (comp 1, `cavity_tiles`) and in a
# force's continuum terms (comp 3). Fixed, never derived from the free memory,
# so the blocks and the bits are a function of the cavity and the basis alone.
# The flop count does not depend on it; at nao 1090 a force block is 46 cavity
# points.
PCM_CAVITY_BLOCK_GB = 0.5
# The memory (GB) a rank may keep its cavity tiles' potential integrals in
# between the continuum's calls at one geometry
# (src.environments.pcm_factorization): the SCF cycles and the response
# solves evaluate the same (nao, nao, k) tiles in every call, twice per
# cycle. Tiles past the budget are evaluated again each time, so the
# integrals and the bits do not depend on it.
PCM_CAVITY_CACHE_GB = 2.0

# Folded ADC(2) nuclear force (src.gradients.adc.ee_gradient)
# eigenvalue tolerance (Hartree) of the root whose force is taken
EE_FORCE_ROOT_TOL = 1e-12
# Newton steps a force may take to polish a root the call solved more loosely
# on the same operator (ee_gradient.polish_root) before it solves the roots
# afresh instead; from a call's root at 1e-8 two to three are taken.
EE_FORCE_POLISH_STEPS = 8
# A state model's force re-solves its root at EE_FORCE_ROOT_TOL; at the call's
# own field its omega must equal the call's to this many times the call's
# conv_tol, or the force is another state's (ee_state_model, follow='index').
# Water and formaldehyde 6-31G, roots 0-2: at most 1.9e-10 Ha apart at 1e-8.
EE_FORCE_OMEGA_MATCH = 10.0

# Tiled correlation force (src.gradients.df_correlation_force_tiled)
# (kt, nv, no, nv) arrays alive in one MP2 tile: I, D, tau, lambda, a product
DF_FORCE_MP2_TILE_ARRAYS = 5
# ... and in one tile of ee_relaxed_density.tiled_pieces
DF_FORCE_PIECES_TILE_ARRAYS = 14
# ... and in one tile of ee_pair_density.tiled_pair_doubles: two roots' H, w and R,
# their (Z, W) in the doubles' Fock block, the denominator and the temporaries
DF_FORCE_PAIR_TILE_ARRAYS = 16
# ... and in one tile of ee_transition_adjoint.amplitude_adjoint, beside two per weight:
# tau, ts, the two roots' (Z, W), (ts + tau), the denominator, lambda, another tile's
# tau and ts and the temporaries of the index products
EE_TRANSITION_ADJOINT_TILE_ARRAYS = 14
# ... and in one tile of ee_vector_adjoint.vector_adjoint: tau, ts, the two roots'
# (Z, W), the denominator, the sides' free doubles in pairs, another tile's (Z, W) of
# both roots and the temporaries; counted for six sides (three operator components,
# two roots), where a pass now holds the two of one weight: an upper count
EE_VECTOR_ADJOINT_TILE_ARRAYS = 30
# (chunk, nao, block) arrays alive per unit of an AO shell block
DF_FORCE_BLOCK_ARRAYS = 5

# pdaggerq prints term coefficients rounded to seven decimals (1/576 -> 0.0017361);
# the exact rational is recovered within half a unit of the last printed digit
# (src/CodeGeneration/pdaggerq_interface.exact_coefficient).
PDAGGERQ_COEFFICIENT_PRINT_TOLERANCE = 5.5e-8

# Seed of the random directions solve_symmetric's lowest-k completion starts
# its solve on the complement of the converged roots from.
DAVIDSON_COMPLETION_SEED = 0
# Hartree. That solve's correction r / (d - aim) aims this far below the lowest
# level it can end at until its residual norm is below the same number, and at
# its Ritz value after that.
DAVIDSON_COMPLETION_SHIFT = 0.01

# Root following (Solvers.davidson.overlap_pick): two Ritz vectors whose
# overlaps on the followed reference differ by less than this are a tie,
# broken by energy (the roots beyond the reference's rank have overlap ~0).
DAVIDSON_FOLLOW_OVERLAP_TIE = 1e-6

# Generated charged-ADC solves (SingleReference.ADC.sigma_driver): the exact
# k=2 downfold's outer omega iterations, the residual cap of its inner
# Davidson, and the floor on |omega - K2| that keeps a Schur pole off the
# current omega (Ha; the guard keeps the pole's side, warns and flags).
ADC_DOWNFOLD_MAX_OUTER = 50
ADC_DOWNFOLD_DAVIDSON_TOL_CAP = 1e-8
ADC_SCHUR_POLE_GUARD = 1e-10

# Largest raw block of the non-Dyson intermediate-state representation, in
# matrix elements, that `isr_operator.OperatorISR` holds as an array (applied by
# BLAS instead of the generated applies, once per order); classes whose
# diagonal block fits also get their effective states precomputed. 2**27
# elements is 1 GiB of float64: at CO2/aug-cc-pVDZ the 1h and 2h1p classes fit,
# the 3h2p class and its couplings to 2h1p do not.
ISR_DENSE_BLOCK_ELEMENTS = 2 ** 27

# The quasi-boson Z-vector solve (`gradients.gwbse.targets.solve_Z`): its conjugate
# gradient stops at |r| <= QB_Z_SOLVE_TOL max(1, |rhs|) within QB_Z_MAX_ITER
# iterations and is accepted while |mv(z) - rhs| / max(1, |rhs|) stays below
# QB_Z_RESIDUAL_REL; two eigenvalues closer than QB_Z_DEGENERATE_REL times
# their scale are one in its divided differences, and a diagonal below
# QB_Z_PRECONDITIONER_FLOOR preconditions with 1.
QB_Z_SOLVE_TOL = 1e-10
QB_Z_MAX_ITER = 4000
QB_Z_RESIDUAL_REL = 1e-6
QB_Z_DEGENERATE_REL = 1e-12
QB_Z_PRECONDITIONER_FLOOR = 1e-10

# The fragment partition (`src.fragments.partition`): the cycle cap of its Davidsons,
# the iteration cap of its batched conjugate gradient, the Newton steps of its
# pole guard, and the Feshbach oracle's root tolerance (Ha) and step cap.
FRAGMENT_DAVIDSON_MAX_CYCLE = 500
FRAGMENT_CG_MAX_ITER = 2000
FRAGMENT_POLE_NEWTON_STEPS = 30
# The fold of the pairs as a function of energy (`src.fragments.spectral_fold`): its block-Lanczos run looks at A(z)
# first after FIRST_CHECK blocks and then each time the basis is CHECK_GROWTH times longer, ends when nothing moved by
# more than CONV_TOL (Ha) between two looks, and after MAX_BLOCKS blocks at the latest. A new vector with less than
# DEPENDENT_TOL of its length left after orthogonalization is dropped; it would couple to A(z) by the square of that.
# Diabats whose overlap in the metric is off the unit matrix by more than NORM_TOL are refused.
# J at a diabat that changes by more than BROADENING_BAR (relative) when its broadening is doubled is flagged; evenly
# spaced pairs reach it at a broadening of 0.4 to 0.5 times their spacing. Diabats within SAME_DIABAT (Ha) of each other
# are tested as one block: wide enough for a degeneracy that fits and lattice sums split.
SPECTRAL_FOLD_FIRST_CHECK = 10
SPECTRAL_FOLD_CHECK_GROWTH = 1.25
SPECTRAL_FOLD_CONV_TOL = 1e-9
SPECTRAL_FOLD_MAX_BLOCKS = 2000
SPECTRAL_FOLD_DEPENDENT_TOL = 1e-10
SPECTRAL_FOLD_NORM_TOL = 1e-8
SPECTRAL_FOLD_BROADENING_BAR = 0.1
SPECTRAL_FOLD_SAME_DIABAT = 1e-5
FESHBACH_ROOT_TOL = 1e-13
FESHBACH_ROOT_MAX_ITER = 100

# The one floor of a finite-difference step ladder's ratio of successive
# differences (Richardson), below which the ratio is not formed.
FD_LADDER_RATIO_FLOOR = 1e-12

# Every route by which a quasiparticle energy of the cubic chain reaches the
# real axis; each consumer takes a named subset of this one vocabulary. The
# contour's residue backends ('explicit', 'laplace'), the pole model ('sop'),
# 'none' (refuse a residue) and 'auto' (a backend decided per geometry), and
# CONTINUATION_ROUTE, the Pade continuation of the space-time Sigma_c(i.omega)
# (`GW.qp_energy.MODE_CONTINUATIONS`), which takes no residues and has no
# adjoint: energies at one geometry only. The ZERO_FREQUENCY_ROUTES never
# leave the imaginary axis: the whole quasiparticle Hamiltonian from
# Sigma_c(i.omega) at omega = 0, without its slope there ('static') or with it
# ('linearized'), and an adjoint (`gradients.gwbse.qp_zero_frequency`).
CONTINUATION_ROUTE = 'pade'
ZERO_FREQUENCY_ROUTES = ('static', 'linearized')
RESIDUE_ROUTES_ALL = ('explicit', 'laplace', 'sop', 'none', 'auto',
                      CONTINUATION_ROUTE) + ZERO_FREQUENCY_ROUTES
# 1 - dSigma_c/d(i.omega) at zero has no eigenvalue below 1; one lower than
# this much below it is a quadrature error, warned about and flagged.
QP_INVERSE_Z_BELOW_ONE_TOL = 1e-4

# The spin-coupling factors of a spin-orbit element: with |S_ia>, |T^M_ia> the
# orthonormal spin-adapted singles and h the coefficient of sigma,
# <S_I|H_SO,z|T_J,0> = VV - OO and <0|H_SO,z|T_J,0> = sqrt(2) sum h_ia X_ia.
# They play the role sqrt(2) plays in `oscillator_strengths`: the spin
# adaptation's own factor, in the same spatial-orbital normalization. Halving
# them is the sigma/s confusion, and it is invisible to every ratio,
# invariance and route-agreement test.
EXCITED_SPIN_FACTOR = 1.0
GROUND_SPIN_FACTOR = math.sqrt(2.0)

# Davidson guess: two orbital-energy differences closer than this (Ha) count
# as one degenerate set, which the guess then takes whole. pyscf's tdscf uses
# the same value and the same window (`deg_eia_thresh`); the splittings it has
# to absorb are the DF and SCF noise on a true degeneracy, ~1e-5 Ha on benzene.
DAVIDSON_GUESS_DEG_TOL = 1e-3
# Ha. The smallest |d - omega| a Davidson correction or Jacobi-Davidson
# preconditioner divides by: a pair on the Ritz value is not divided by zero.
DAVIDSON_DENOMINATOR_FLOOR = 1e-8
# A new harmonic-Davidson direction that keeps less than HARMONIC_DAVIDSON_DROP of its norm after orthogonalization
# to the space lies in it and is dropped.
HARMONIC_DAVIDSON_DROP = 1e-8
# It is orthogonal to the space to rounding once a pass of the orthogonalization leaves more than
# HARMONIC_DAVIDSON_KEPT of its norm.
HARMONIC_DAVIDSON_KEPT = 0.5

# Polarizable sites: Thole's exponential-damping factor (dimensionless), and
# the separation (Bohr) below which two sites are coincident, which no damping
# can rescue -- a site list with a genuine duplicate is an input error.
THOLE_FACTOR = 2.5874
MIN_SITE_SEPARATION = 1e-6

# Bohr. The box of the single-descent ISDF radius search; every cached and
# shipped grid was searched in it, so their keys depend on it
# (`separable_ri.ELEMENT_R_MAX` is the multi-start box).
SINGLE_DESCENT_R_MAX = 5.0

# Laplace quadrature points of the fused rank>=3 amplitudes in the MP3/MP4
# densities (DensityMatrix drivers, ADC static corrections).
MPN_DENSITY_LAPLACE_NTAU = 6

# Excitation-energy ADC (eeADC): channel sizes up to which a solve is a dense
# diagonalization instead of a Davidson. Below EE_ADC_DENSE_LIMIT, Davidson's
# subspace goes linearly dependent long before it converges (a 59-dimensional
# open-shell sector did); every route honours it. With the fold, the singles
# channel up to EE_FOLD_DENSE_LIMIT builds A_eff densely: n products per Newton
# step against a Davidson's dozen, so only where Davidson would run out of space.
EE_ADC_DENSE_LIMIT = 2000
EE_FOLD_DENSE_LIMIT = 64
# (no, nj, nv, nv) slab blocks one slab of the restricted DF ADC(2) coupling
# kernel holds at once (ee_r_sigma_df; the traced peak of a slab), what
# slab_plan budgets the slab width with.
EE_COUPLING_SLAB_BLOCKS = 11
# (nk, nv, nm) slab blocks one slab of the GW fold's eq 66 kernel holds at once
# (ee_gw_pieces; the traced peak of a slab), what slab_plan budgets the slab
# width with.
EE_GW_SLAB_BLOCKS = 3
# The Laplace grid target of the GW and dBSE2 folds' kernel_laplace:
# max |1 - x sum_t w_t exp(-τ_t x)| on its range scaled to [1, R]
# (time_frequency.laplace_test_error, relative=True), the relative error of every
# p = 1 term; the absolute residual lets terms far above min D drift as R grows.
# The grid is fitted to 1/x only: the p = 2 terms (the derivative image, weights
# w_t τ_t) are not bounded by it, pointwise 2e-9 on [0.3, 8], 8e-9 on [0.3, 40],
# 3.4e-8 on [0.01, 100]; water 6-31G, every vector: <= 1.2e-10
EE_GW_LAPLACE_TARGET = 1e-9

# Progress lines of a run's long stages (`Base.progress`): a stage prints its
# first line once it has run PROGRESS_FIRST_SECONDS, then the next after
# PROGRESS_EVERY_SECONDS and each later one after PROGRESS_GROWTH times the
# wait before it, up to PROGRESS_LONGEST_SECONDS between two lines, so a stage
# of hours keeps reporting for as long as it runs and its log stays short (its
# last line when it ends included); the heartbeat looks every
# PROGRESS_POLL_SECONDS. A walk step's stages on a small molecule print
# nothing; a reference build of hours on an emitter prints where it is every
# few minutes, then every hour.
PROGRESS_FIRST_SECONDS = 60.0
PROGRESS_EVERY_SECONDS = 300.0
PROGRESS_GROWTH = 1.1
PROGRESS_LONGEST_SECONDS = 3600.0
PROGRESS_POLL_SECONDS = 5.0

# IP-UCC (`SingleReference.CC.ucc`): the projective ground state stops when
# max |residual| (Hartree) is below UCC_CONV_TOL, by quasi-Newton steps with a
# DIIS space of UCC_DIIS_SPACE vectors in at most UCC_MAX_CYCLE iterations; a
# cation root is converged at residual norm UCC_ROOT_RESIDUAL_TOL and
# eigenvalue change UCC_ROOT_EIG_TOL (Hartree), within UCC_ROOT_MAX_CYCLE
# Davidson iterations on at most UCC_ROOT_MAX_SUBSPACE trial vectors; an M_s
# sector of at most UCC_DENSE_LIMIT determinants is diagonalized densely.
UCC_CONV_TOL = 1e-10
UCC_MAX_CYCLE = 300
UCC_DIIS_SPACE = 8
UCC_ROOT_RESIDUAL_TOL = 1e-7
UCC_ROOT_EIG_TOL = 1e-12
UCC_ROOT_MAX_CYCLE = 200
UCC_ROOT_MAX_SUBSPACE = 40
UCC_DENSE_LIMIT = 40
# Dyson-form UCC: the smallest admissible eigenvalue of the satellite metric 1 - S^T S after the satellites are
# orthogonalized to the orbital vectors (Loewdin); below it an orbital vector lies in the span of the satellites.
UCC_LOWDIN_FLOOR = 1e-10
# Below UCC_LOWDIN_SERIES_S2 the Loewdin factor ((1 - s^2)^(-1/2) - 1) / s^2 is taken from its series 1/2 + 3/8 s^2,
# whose O(s^4) error is far below round-off there (the closed form loses digits as s^2 -> 0).
UCC_LOWDIN_SERIES_S2 = 1e-8
# Dyson-form UCC keeps the orbital-satellite overlaps S and couplings U as dense n x n_satellite rows: above
# UCC_DYSON_ROW_LIMIT elements (8 bytes each, two such matrices plus their unpacked spin blocks while they are built)
# a system is refused, since the matrix-free products that larger satellite spaces need are not built.
UCC_DYSON_ROW_LIMIT = 50_000_000
# Folded UCC self-energy (`SingleReference.CC.ucc.folded`): block Lanczos from the primary unit vectors in at most
# UCC_FOLD_MAX_STEPS blocks; a Krylov direction whose singular value is below UCC_FOLD_DEFLATION_TOL times the
# largest of its block is dropped (an invariant subspace); every UCC_FOLD_CHECK_EVERY blocks the roots with weight
# above UCC_FOLD_WEIGHT_MIN are compared with the Ritz values of the previous check, and the run stops when each lies
# within UCC_FOLD_ROOT_TOL (Ha) of one and H_eff(i nu) on UCC_FOLD_CHECK_NU_HA (first, last, count; Ha,
# log-spaced) moves less than UCC_FOLD_SIGMA_TOL (Ha) per element.
UCC_FOLD_MAX_STEPS = 400
UCC_FOLD_DEFLATION_TOL = 1e-10
UCC_FOLD_CHECK_EVERY = 5
UCC_FOLD_WEIGHT_MIN = 0.1
UCC_FOLD_ROOT_TOL = 1e-10
UCC_FOLD_CHECK_NU_HA = (1e-2, 1e2, 16)
UCC_FOLD_SIGMA_TOL = 1e-9
# Satellite roots of a UCC cation matrix per irrep (`SingleReference.CC.ucc.satellites`): a root is converged at
# residual norm UCC_SATELLITE_RESIDUAL_TOL and eigenvalue change UCC_SATELLITE_EIG_TOL (Ha) within
# UCC_SATELLITE_MAX_CYCLE iterations; the Davidson space holds at least UCC_SATELLITE_MAX_SUBSPACE vectors, the
# harmonic one (interior Dyson roots) UCC_HARMONIC_SPACE_PER_ROOT per root and keeps UCC_HARMONIC_KEEP_PER_ROOT
# harmonic Ritz vectors per root at a restart: an interior cluster of satellites needs a long Krylov history, and a
# space of 40 for 9 roots restarts every second iteration. An irrep is solved for UCC_SATELLITE_BUFFER roots beyond
# the 1h+2h1p rank of its labelled states and started from UCC_SATELLITE_START_EXTRA more 1h+2h1p roots than it solves.
UCC_SATELLITE_RESIDUAL_TOL = 1e-5
UCC_SATELLITE_EIG_TOL = 1e-9
UCC_SATELLITE_MAX_CYCLE = 200
UCC_SATELLITE_MAX_SUBSPACE = 40
UCC_HARMONIC_SPACE_PER_ROOT = 6
UCC_HARMONIC_KEEP_PER_ROOT = 3
UCC_SATELLITE_BUFFER = 4
UCC_SATELLITE_START_EXTRA = 4
# The ordinary (lowest-root) Davidson of an IP-UCC irrep holds at least UCC_SATELLITE_DAVIDSON_SPACE_PER_ROOT vectors
# per root. Labels: occupied orbital energies closer than UCC_SATELLITE_SHELL_DEGENERACY (Ha) form one degenerate shell;
# cation roots closer than UCC_SATELLITE_STATE_DEGENERACY (Ha) are components of one state (converged roots agree to
# ~1e-8); a 1h weight above UCC_SATELLITE_ONE_H_ALLOWED means the state's symmetry couples to 1h (a forbidden coupling
# is zero to rounding); ||S_- psi_2h1p||^2 / ||psi_2h1p||^2 is 0 for a doublet and 3 for a quartet, and a root below
# UCC_SATELLITE_DOUBLET_MAX_RATIO is a doublet; a 2h1p part of norm^2 below UCC_SATELLITE_SPIN_MIN_NORM carries no
# spin information.
UCC_SATELLITE_DAVIDSON_SPACE_PER_ROOT = 3
UCC_SATELLITE_SHELL_DEGENERACY = 1e-5
UCC_SATELLITE_STATE_DEGENERACY = 1e-5
UCC_SATELLITE_ONE_H_ALLOWED = 1e-8
UCC_SATELLITE_DOUBLET_MAX_RATIO = 1e-3
UCC_SATELLITE_SPIN_MIN_NORM = 1e-6
# Root-gap checks of a converged harmonic set (interior Dyson roots): a probe of UCC_HARMONIC_GAP_PROBE_CYCLES harmonic
# iterations (0: off) on the operator deflated by the converged vectors, from the UCC_HARMONIC_GAP_PROBE_SEEDS diagonal
# elements nearest below the shift; and a dense diagonalization of the doublet block of an irrep with at most
# UCC_SATELLITE_DENSE_LIMIT packed elements (0: off), whose eigenvalues in the covered window must each be a converged
# root within UCC_SATELLITE_CERTIFY_TOL (Ha; converged roots carry residual norms of 1e-5, eigenvalue errors ~1e-10).
UCC_HARMONIC_GAP_PROBE_CYCLES = 20
UCC_HARMONIC_GAP_PROBE_SEEDS = 4
UCC_SATELLITE_DENSE_LIMIT = 2000
UCC_SATELLITE_CERTIFY_TOL = 1e-6

# The +T / CC3 vertical layer of the rate table (`photophysics.vertical_layer`): a correction record belongs to a
# CC2 point when the atoms agree and every coordinate agrees within VERTICAL_LAYER_GEOMETRY_TOL_BOHR in the same frame
# (the record's geometry is the point's own, written at 1e-12 Angstrom; no superposition); the record's own CC2
# energies (E_0 and every omega) must equal the point's within VERTICAL_LAYER_CC2_MATCH_TOL Hartree (the runner's CC2
# roots equal the rate layer's CC2 to 3e-10 Ha, its ground state to 1e-13): a record of another basis, frozen core,
# auxiliary basis or root order, or a stale one, misses that by far more. The geometry hash rounds the coordinates to
# VERTICAL_LAYER_HASH_DECIMALS decimals of a Bohr.
VERTICAL_LAYER_GEOMETRY_TOL_BOHR = 1e-8
VERTICAL_LAYER_CC2_MATCH_TOL = 1e-6
VERTICAL_LAYER_HASH_DECIMALS = 8
# EE-CC3 (SingleReference.CC.drivers.ee): a Davidson root is converged when its residual norm is below EE_CC3_RES_TOL;
# the folded triples equation omega = lambda(omega) is converged when omega moves less than EE_CC3_OMEGA_TOL (Ha), in
# at most EE_CC3_OMEGA_MAX_ITER secant steps; EE_CC3_MAX_CYCLE / EE_CC3_MAX_SPACE bound each Davidson.
EE_CC3_RES_TOL = 1e-7
EE_CC3_OMEGA_TOL = 1e-9
EE_CC3_OMEGA_MAX_ITER = 30
EE_CC3_MAX_CYCLE = 100
EE_CC3_MAX_SPACE = 40
# the CCSD start of the CC3 ground-state iterations is converged to this max |residual| (Ha)
EE_CC3_GROUND_START_TOL = 1e-5
# Taylor terms of the CC3 triples fold about the start frequency in the excited-state Davidson: the model error
# goes like (|w - wc| / triples gap)^EE_CC3_FOLD_ORDERS of the fold and is not seen by the residual check (2 terms
# leave 1e-8 Ha on H2O/6-31G triplets started from CC2; 3 terms stay below 1e-9 for starts within 0.2 eV)
EE_CC3_FOLD_ORDERS = 3
# an EE-CC3 checkpoint directory belongs to the run when its stored orbital energies (Ha) and auxiliary-factor norms
# agree with the run's to this (the same molecule, basis and mean field on another node differ by ~1e-10)
EE_CC3_CHECKPOINT_MATCH_TOL = 1e-6
# ... and its orbitals have the run's signs and rotations inside degenerate shells, which the energies and norms cannot
# see: the image M[p, q] = sum_Q w_Q b[Q, p, q] of the DF factors (w fixed pseudo-random numbers from
# EE_CC3_CHECKPOINT_GAUGE_SEED) is kept per orbital space, and a row p whose off-diagonal entries moved by more than
# this fraction of their largest stored size refuses the directory (a sign flip of orbital p or q moves M[p, q] by
# 2 |M[p, q]|; the same mean field on another node moves it by ~1e-8)
EE_CC3_CHECKPOINT_GAUGE_TOL = 1e-3
EE_CC3_CHECKPOINT_GAUGE_SEED = 20261202
# looser residual norm of an EOM-CCSD or CC3 root (packed singles + doubles), opted into through the cc3 section of
# Numerics (root_residual_tol; default EE_CC3_RES_TOL): at 1e-5 the roots sit within 1e-8 Ha of the 1e-7 ones on
# H2O aug-cc-pVDZ triplets and within 7e-8 Ha on H2O cc-pVDZ singlets, with 23 % fewer triples passes
EE_CC3_ROOT_RES_TOL = 1e-5
# ground-state T3 batches kept per process across the CC3 Jacobian products (GB); the rest is rebuilt per product
EE_CC3_T3_CACHE_GB = 16.0
# a singlet and a triplet triples correction run in one pass (TriplesCorrection.run_pair) when the second state's
# arrays, about EE_CC3_PAIRED_DOUBLES doubles-sized ones (o^2 v^2 each), fit within EE_CC3_PAIRED_EXTRA_GB per
# process; else one after the other (the same results)
EE_CC3_PAIRED_DOUBLES = 8
EE_CC3_PAIRED_EXTRA_GB = 8.0
# on a GPU (cc3.device='gpu') the T3 batches kept on the device take at most this fraction of its memory; the rest of
# the device holds the DF factors, the integral slices, the accumulators and CuPy's pool
EE_CC3_T3_DEVICE_CACHE_FRACTION = 0.25
# doubles held in host memory on a GPU (Numerics cc3.device_doubles 'host', or 'auto' past the fraction below): the
# device copies of the slices the triples read ([p] and [p, q] of each layout) are kept up to this fraction of the
# device memory, the least recently used dropped first
EE_CC3_HOST_DOUBLES_CACHE_FRACTION = 0.10
# cc3.device_doubles 'auto' holds the doubles in host memory when EE_CC3_DEVICE_DOUBLES_COUNT doubles-sized arrays
# (o^2 nv^2) would take more than this fraction of the device memory (a triples correction pass holds about that many
# layouts, raw vectors and accumulators: a molecule of o 72 / nv 359 failed at 18 of them on a 94 GB H100)
EE_CC3_DEVICE_DOUBLES_FRACTION = 0.5
EE_CC3_DEVICE_DOUBLES_COUNT = 20
# a CC3 Jacobian image pass (TriplesPass) holds about EE_CC3_IMAGE_DOUBLES_COUNT doubles-sized arrays on the device
# (raw t2 and r2, their layouts, the Taylor-order accumulators of the triplet fold): with cc3.device_doubles 'auto' its
# doubles go to host memory once that many would pass EE_CC3_DEVICE_DOUBLES_FRACTION of the device
EE_CC3_IMAGE_DOUBLES_COUNT = 40
# a device triples pass (TriplesPass, cc3.device='gpu') runs up to EE_CC3_TRIPLES_BATCH unique triples of one block
# triple and one pattern of equal indices per launch (batched cuBLAS products, the elementwise steps over the stack, the
# images added by one ordered kernel); the batch's work arrays (about a dozen v_t^3 arrays per triple) take at most
# EE_CC3_TRIPLES_BATCH_FREE_FRACTION of the device memory free at the start of the pass. 1: one triple at a time
EE_CC3_TRIPLES_BATCH = 32
EE_CC3_TRIPLES_BATCH_FREE_FRACTION = 0.3
# the Taylor-order doubles accumulators of a device triplet fold pass (Y, F, H per order: o^2 v^2 each) stay whole on
# the device while they take at most EE_CC3_TRIPLES_ACC_FREE_FRACTION of the device memory free at the start of the
# pass; past it (or always with EE_CC3_TRIPLES_ACC_WINDOW True; never with False) they are kept in page-locked host
# memory and only the rows of the occupied blocks of the current triples sit on the device, as many blocks as fit that
# fraction (at least three): the same adds in the same order, the same bits. The same rule places the T3 term's o v^3
# intermediate Xo (built on a ground state's first pass, kept for its later ones, applied one occupied row at a time)
EE_CC3_TRIPLES_ACC_WINDOW = 'auto'
EE_CC3_TRIPLES_ACC_FREE_FRACTION = 0.3
# the T3 cache on a device is sized at its first store: at most EE_CC3_T3_DEVICE_CACHE_FRACTION of the device and at
# most this fraction of the memory free then (free on the device plus CuPy's pool); the rank-one T3 intermediates kept
# in it count against the same budget (plain T3 batches are dropped for them: they are rebuilt per product)
EE_CC3_T3_FREE_FRACTION = 0.5
# T3 batches that do not fit the device cache are kept in page-locked host memory (cc3.t3_host_cache_gb: the most they
# may take, GB, 0 = none; shared equally by the singlet and the triplet batches), each read back to the device at
# about 25 GB/s where a rebuild takes a few times longer. Never at the cost of the host: a batch is not stored while
# the host memory of the job (its cgroup limit, else MemAvailable) left free would drop below EE_CC3_T3_HOST_RESERVE_GB.
EE_CC3_T3_HOST_CACHE_GB = 40.0
EE_CC3_T3_HOST_RESERVE_GB = 30.0
# CC2 products and T1 dressing on the device (cc3.cc2_on_device) are used while their device arrays (the dressed
# (vir, vir) factors, M_s, about 6 factor-sized temporaries of the dressing, a few tiles) stay below this fraction of the
# device memory (split between the ranks sharing it); above it they run on the host
EE_CC3_CC2_DEVICE_FRACTION = 0.35
# the RI-CCSD kernel (ccsd.kernel.CCSDKernel) on a device holds, besides the ground-state intermediates it keeps for its
# groups of terms, at most EE_CC3_CCSD_KERNEL_DOUBLES doubles-sized arrays (o^2 nv^2: T2 and its same-spin block, the
# H^ blocks and combined blocks it keeps, 17 of them for a triplet, and the temporaries of one right or left product),
# EE_CC3_CCSD_KERNEL_FACTORS factor-sized ones (naux n^2: the dressed factors, the CC2 singles' copy of them, a
# product's derivative factors) and EE_CC3_CCSD_KERNEL_PAIRS of naux o nv (the X.T2 contractions it keeps): the bound
# of CH2O/aug-cc-pVDZ (all-electron and frozen core), H2O/aug-cc-pVTZ and C2H4/cc-pVDZ, singlet and triplet, tiles
# as they come and scaled to a 34-occupied, 328-virtual molecule (2-7 % above each). The model is that bound times
# EE_CC3_CCSD_KERNEL_MARGIN. The kernel runs on the device while the model takes at most EE_CC3_CCSD_DEVICE_FRACTION
# of what the device can give when it is made (split between the ranks sharing it); its kept intermediates take the
# rest of that fraction, at most EE_CC3_CC2_DEVICE_FRACTION of what the device can give
EE_CC3_CCSD_KERNEL_DOUBLES = 39
EE_CC3_CCSD_KERNEL_FACTORS = 3
EE_CC3_CCSD_KERNEL_PAIRS = 8
EE_CC3_CCSD_KERNEL_MARGIN = 1.15
EE_CC3_CCSD_DEVICE_FRACTION = 0.75
# the GPU path against the CPU path (cuBLAS sums in another order): images, moments and T3 doubles images within
# EE_CC3_DEVICE_IMAGE_BAR of the largest element, relative; frequencies within EE_CC3_DEVICE_OMEGA_BAR (Ha)
EE_CC3_DEVICE_IMAGE_BAR = 1e-12
EE_CC3_DEVICE_OMEGA_BAR = 1e-10
# gate of the EE-CC3 tests against their references (Ha)
EE_CC3_ORACLE_GATE_TOL = 1e-8
# extra roots solved alongside the requested ones in the folded CC2 Davidsons (a Davidson for k roots can miss one)
EE_CC3_ROOT_BUFFER = 3
# residual of the interpolated folded-model Davidsons that locate the CC2 roots (they finish in exact secants)
EE_CC3_CHECK_RES_TOL = 1e-3
# left CC2 roots within this of a right root (Ha) count as its (possibly degenerate) partners
EE_CC3_DEGENERACY_HA = 1e-3
# multimodel CC3 solvers (SingleReference.CC.cc3.model): the quasi-Newton step of the ground state solves
# A0 dt = -Omega to relative residual MM_GROUND_INNER; the inner model root of an excited state is converged to
# MM_EXCITED_INNER x the outer residual (at least MM_INNER_FLOOR x the root tolerance); each inner solve takes at
# most MM_INNER_MAX_CYCLE CCSD-form products on at most MM_INNER_MAX_SPACE inner vectors. Exact at any value (the
# outer loops stop on the CC3 residual); they set only the split between triples passes and o^2 v^4 products.
MM_GROUND_INNER = 1e-1
MM_EXCITED_INNER = 1e-1
MM_INNER_FLOOR = 0.1
# a vector of unit norm is taken as already in the inner space (not added) when 1 - |U v|^2 is below this (squared
# distance 1e-14: rounding of the difference is a few 1e-16; add decides on FOLDED_LINDEP_TOL after orthogonalization)
INNER_DEPENDENT = 1e-14
MM_INNER_MAX_CYCLE = 60
MM_INNER_MAX_SPACE = 60
# host memory of the CC3 root solver (cc3.model.solver_spaces): the outer space keeps 2 + EE_CC3_FOLD_ORDERS
# packed vectors per outer vector (the vector, S + F_0, F_1 .., A0 image), the inner space 2 per inner vector, beside
# MM_SOLVER_WORK_VECTORS of work (the model's Ritz vector, residual and step, a new vector's images); while the full
# spaces (EE_CC3_MAX_SPACE outer, MM_INNER_MAX_SPACE inner) pass the cc3 section's solver_host_gb (default
# EE_CC3_SOLVER_HOST_GB) both are made smaller,
# MM_INNER_PER_OUTER inner vectors per outer one, at least MM_OUTER_MIN_SPACE outer vectors (a thick restart keeps two
# and the avoided roots) and 3 more inner than outer ones; below that the smallest spaces go to a mapped file. Exact at
# any size (the roots are accepted on the CC3 residual): only the triples passes and A0 products taken change
EE_CC3_SOLVER_HOST_GB = 140.0
MM_SOLVER_WORK_VECTORS = 12
MM_INNER_PER_OUTER = 2
MM_OUTER_MIN_SPACE = 4
# a device run keeps the CC3 root solver's inner vectors and their A0 images (cc3.model.InnerSpace) in device
# memory while both stacks stay within MM_INNER_DEVICE_FRACTION of the device memory and each growth (by
# MM_INNER_DEVICE_GROW rows) within MM_INNER_DEVICE_FREE_FRACTION of what is free then, less the RI-CCSD kernel's
# model (its products take it again at each call); past that they move to host memory for good (the same values:
# copies). Exact either way; only where the products run changes
MM_INNER_DEVICE_FRACTION = 0.25
MM_INNER_DEVICE_FREE_FRACTION = 0.5
MM_INNER_DEVICE_GROW = 8
# triples densities of the CCSDR(3)-type correction (cc3.triples.SingletTriples.correction): summed in
# triple order over chunks of this many unique triples (one ordered_sum per chunk), so the chunk sizes, and hence the
# bits, do not depend on the rank count
CC3_TRIPLES_DENSITY_CHUNK = 16
# interpolated folded Davidson (Solvers.folded_davidson): fold images at FOLDED_NODES Chebyshev frequencies
# per trial vector; subspace fixed points to FOLDED_SUBSPACE_OMEGA_TOL (Ha); trial vectors below FOLDED_LINDEP_TOL
# after orthogonalization are dropped
FOLDED_NODES = 5
FOLDED_SUBSPACE_OMEGA_TOL = 1e-12
FOLDED_LINDEP_TOL = 1e-8
# node range of the folded CC2 model: from FOLDED_RANGE_LOW x the lowest orbital-energy gap (CC2 roots lie up to
# several eV below their gaps) to the (nroots + buffer)-th gap, at most FOLDED_POLE_MARGIN x the lowest doubles energy
FOLDED_RANGE_LOW = 0.2
FOLDED_POLE_MARGIN = 0.8
# RI-CC2 folded doubles and RI-CCSD rows (SingleReference.CC.cc2.kernel, ccsd.kernel): built per tile of occupied
# rows, each tile's doubles array at most CC2_TILE_ELEMENTS elements and at least CC2_MIN_TILES tiles (rows permitting) to deal over MPI ranks; the
# sizes do not depend on the rank count, so every rank count gives the same bits
CC2_TILE_ELEMENTS = 2 ** 24
CC2_MIN_TILES = 16
# DF coupled-cluster terms (SingleReference.CC.dfbase.hamiltonian): integral blocks built from the DF factors are kept
# up to this many GB
DF_CC_INTEGRAL_CACHE_GB = 8.0
# size (elements) of one array in a blocked DF coupled-cluster term or triples batch: the ladder integral block of a
# virtual block (|A| nv^3; in the RI-CCSD kernel |B| nv^2 per virtual row) and a triples batch (nv^3 |I||J||K|) are
# sized to stay near it (at least one index)
DF_CC_BLOCK_ELEMENTS = 2 ** 27
# largest intermediate (elements) opt_einsum may form in one DF coupled-cluster term
DF_CC_MEMORY_LIMIT = 2 ** 28
# element-wise work on one DF coupled-cluster triples array (transposed sums, denominators, products) is split over
# the process's threads in blocks of one axis above this many elements; numpy's element-wise loops use one thread
DF_CC_THREADED_ELEMENTS = 2 ** 18
# DF CC2/CCSD ground states (SingleReference.CC.drivers.ee): max |residual| below this (Ha); the RI Fock matrix and
# DIIS leave a noise floor near 1e-9, and amplitudes at 1e-8 move excitation energies by far less than 1e-8 Ha
DF_CC_CONV_TOL = 1e-8
# DIIS space and iteration cap of the DF CC2/CCSD/CC3 ground states
DF_CC_DIIS_SPACE = 8
DF_CC_MAX_CYCLE = 300
# frozen natural virtuals beyond CC2 in the EE-CC3 family (SingleReference.CC.fno): natural virtuals of the
# ground-state MP2 + CC2 state densities with occupation above this are kept; the runner's suggested --fno cut
FNO_OCCUPATION_THRESHOLD = 1e-5
# Taylor moments of sum_mu p_mu / (w - D_mu) about the model root w0: the series converges with ratio
# |w - w0| / min |w0 - D_mu| (about 1e-2 for a valence state), so CC3_TRIPLES_MOMENTS terms reach 1e-16 relative
CC3_TRIPLES_MOMENTS = 8
# multilevel CC3 (SingleReference.CC.mlcc.multilevel, the 'mlcc3' method): the CCSD space keeps the CC2 natural
# orbitals (occupied and virtual) holding 1 - MLCC3_CUT_CCSD of their density's trace, the triples space every occupied
# orbital of the CCSD space and the virtuals of the T(CC2) triples density holding 1 - MLCC3_CUT_T3 of its trace
# inside the CCSD virtuals (Numerics.cc3.mlcc3_cut_ccsd, mlcc3_cut_t3)
MLCC3_CUT_CCSD = 1e-3
MLCC3_CUT_T3 = 1e-2
# a triples density of another run without AO coefficients is taken as this run's (mlcc.multilevel.usable_density)
# only when the projectors on the two runs' frozen natural virtuals agree to this (in canonical-orbital coordinates)
MLCC3_DENSITY_GAUGE_TOL = 1e-6

# CC2 gradients and properties (src.gradients.cc2): the ground state is converged to max |Omega| below
# CC2_GROUND_TOL (Ha) and every root polished (Solvers.folded_davidson.model_root) to a right and left residual norm
# below CC2_ROOT_RESIDUAL, the default of Numerics.cc3.cc2_root_residual (the folded route in at most
# CC2_ROOT_MAX_STEPS fixed-point steps on w); the multipliers (t-bar, the excited-state z) to a residual norm below
# CC2_MULTIPLIER_TOL, the default of Numerics.cc3.cc2_multiplier_tol, within CC2_MULTIPLIER_MAX_CYCLE restarted
# GMRES cycles. A root whose unit left and right vectors overlap below CC2_BIORTHOGONAL_MIN is flagged as a
# near-complex pair.
CC2_GROUND_TOL = 1e-11
CC2_ROOT_RESIDUAL = 1e-10
CC2_ROOT_MAX_STEPS = 200
# the folded route's inner linear solve at a fixed w (gradients.cc2.folded_roots) stops at this fraction of the root
# residual, so that the outer fixed point on w, which asks for the root residual, is not held up by the inner one
CC2_FOLDED_INNER_FRACTION = 0.1
# two folded CC2 roots, refined one by one, stand on one state when their unit right singles are parallel beyond this
# |cosine| (distinct roots of one spin, even of a near-degenerate pair, keep their singles far from parallel)
CC2_ROOTS_COINCIDE_COS = 0.99
CC2_MULTIPLIER_TOL = 1e-10
CC2_MULTIPLIER_MAX_CYCLE = 200
# the multiplier solves' GMRES restart length (Krylov vectors per cycle)
CC2_GMRES_RESTART = 40
CC2_BIORTHOGONAL_MIN = 0.5
# The dense CC3 oracle (SingleReference.CC.cc3.lagrangian_oracle, gradients.cc3): Jacobian products and second
# derivatives are complex steps of this size through the oracle's residual and reverse pass (exact to O(step^2), no
# cancellation; a step, not a tolerance).
CC3_ORACLE_COMPLEX_STEP = 1e-30
# multilevel CC3 space response (gradients.cc3.mlcc3_space_response): a cut whose occupation gap ratio
# (n_k - n_k+1) / n_k is below MLCC3_CUT_GAP_MIN raises 'mlcc3_cut_in_small_gap'. Calibrated on water 6-31G and CH2O
# cc-pVDZ: at a ratio of 0.013 the force still meets finite differences to 2e-9 Ha/Bohr, so the flag does not guard
# the force; it warns that the two orbitals at the cut can swap within a geometry step (the ratios move by up to
# 0.2 per Bohr along water's O z coordinate, so 0.05 closes only beyond 0.25 Bohr). A re-selected kept space whose
# smallest overlap singular value with the carried reference one is below MLCC3_SELECTION_OVERLAP_MIN counts as a
# selection change (the design's V3 detector)
MLCC3_CUT_GAP_MIN = 0.05
MLCC3_SELECTION_OVERLAP_MIN = 0.9
# the gap-seeking count: the count of a cut moves to the largest occupation gap ratio within MLCC3_GAP_WINDOW of
# the threshold's count; a multilevel force converges the CC2 right vectors of its selection density to
# MLCC3_FORCE_CC2_RESIDUAL_TOL (residual norm) and MLCC3_FORCE_OMEGA_TOL (their omega)
MLCC3_GAP_WINDOW = 2
MLCC3_FORCE_CC2_RESIDUAL_TOL = 1e-11
MLCC3_FORCE_OMEGA_TOL = 1e-12
# the CC2 roots of one spin a CC2 state model solves when Numerics.cc3.cc2_nroots is None (at least root + 1)
CC2_STATE_NROOTS = 3
# Hartree. A CC2 state model's force at the field of its last call must find that call's omega to this (the same
# roots solved again on the same orbitals agree to the polish's few 1e-12); further apart it is flagged
# 'cc2_force_omega_mismatch' (gradients.cc2.cc2_state_model)
CC2_FORCE_OMEGA_MATCH = 1e-9
# A biorthogonal pair's elements (CC2): the product of the two directed elements V_mn V_nm (s F_mn F_nm for a
# coupling) counts as of the wrong sign only below -BIORTHOGONAL_SIGN_TOL x its largest component (rounding of a
# product that vanishes by symmetry is a few 1e-16 of the scale), and an operator counts as symmetric or antisymmetric
# when O -/+ O^T is below BIORTHOGONAL_SIGN_TOL x max |O| (properties.transition_moments.symmetrized_elements,
# gradients.cc2.cc2_coupling.coupling_product)
BIORTHOGONAL_SIGN_TOL = 1e-12
# A CC2 Herzberg-Teller path's left-right averaged coupling and the rate layer's sqrt(-F_mn F_nm) may differ by this
# fraction of the average's norm before the average is flagged 'cc2_ht_average_mismatch'
# (properties.cc2_spin_vibronic): beyond it the biorthogonal pair is far from Hermitian and the average is a real
# approximation
HT_AVERAGE_MISMATCH = 0.05
# The singles-doubles densities on spin blocks (sd_density_blocks) cut a term into tiles along one letter
# when its doubles operands or largest einsum intermediate would exceed this many bytes.
SD_DENSITY_TILE_BYTES = 2 ** 30
# The CC2 Lagrangian of the forces, whole doubles ('dense', the reference) or singles only with the doubles
# made per occupied tile ('folded'); Numerics.cc3.cc2_route
CC2_ROUTES = ('dense', 'folded')
# DistributedDavidson.follow flags a near tie ('distributed_davidson_follow_near_tie'): another real Ritz vector of the
# final subspace whose squared overlap with the target (or guess) vector exceeds DIST_DAVIDSON_FOLLOW_TIE_RATIO times
# that of the followed root, and whose squared cosine with the followed root is at most 1 - that ratio (a nearly
# parallel Ritz vector is the same state). Then the target does not pin which root is followed, and the outcome can
# change with differences of 1e-11 in the vectors (CH2O/STO-3G EE-EOM-CCSDT, third singlet: target weight 0.14).
DIST_DAVIDSON_FOLLOW_TIE_RATIO = 0.5
# How far two IP/EA-EOM-CCSDT runs of the same calls in one process may put a root energy or the ground-state energy
# apart (Ha) above one thread; at one thread they agree bit for bit. pyscf's integral transform and threaded GEMM
# (lib.ddot) add their partial sums in the order the threads finish, so the integrals already differ by a few 1e-15 and
# every later stage inherits it; the solves themselves repeat bit for bit on one ground state. Measured on H2O/STO-3G
# at 2 and 4 threads: ground-state energy 1e-14 to 6e-14, host roots 1e-15 to 7e-14, device roots 3e-15 to 2e-14,
# except the device IP root of HOMO-1 at 1.6e-11 (2 threads) to 2.6e-11 (4 threads). 1e-10 with headroom; a defect
# moves a root by whole mHa.
EOM_ROOT_THREADED_SUM_TOL = 1e-10
# Vertex-corrected self-consistent GW (GW.scgw_vertex); defaults of Numerics.scgw_vertex, which a run overrides.
# omega_max of an IR grid that holds Sigma_c(tau) = -G W is this factor times the reference's max |eps - mu|: it decays
# with the sum of a one-particle and a screening energy. Its inverse over omega_max is the first panel of the
# dynamical vertex's time quadrature
SCGW_WMAX_FACTOR = 3.0
SCGW_VERTEX_SOLVERS = ('tau', 'dense')
# GMRES for the rows of the static BSE: relative residual, Krylov space per restart, restarts
SCGW_VERTEX_GMRES_TOL = 1e-10
SCGW_VERTEX_GMRES_RESTART = 60
SCGW_VERTEX_GMRES_RESTARTS = 200
# The static screening from the BSE's own response: max |delta W0| at its fixed point (orthonormal auxiliary metric)
# and the most solves at Omega = 0
SCGW_BSE_SCREENING_TOL = 1e-10
SCGW_BSE_SCREENING_MAX_CYCLE = 100
# On ISDF factors the exchange of kernel and closing runs on the interpolation points whose products X_Pt X_Pv span
# every other point's to this relative squared residual (pivoted Cholesky of the product Gram); 0 is the full grid
SCGW_VERTEX_EXCHANGE_TOL = 1e-10
# First-order dynamical vertex: the internal times on Gauss-Legendre panels of QUAD_POINTS nodes, growing by QUAD_RATIO
# from every breakpoint (5e-10 against a three times denser rule at beta = 1000); G and W~ in their discrete Lehmann
# representation at DLR_EPS; the screened line at each node kept to eigenvalues above RANK_TOL times its largest
SCGW_VERTEX_QUAD_POINTS = 8
SCGW_VERTEX_QUAD_RATIO = 4.0
SCGW_VERTEX_DLR_EPS = 1e-10
SCGW_VERTEX_RANK_TOL = 1e-13
# The nested cycle ends when a rebuilt correction moves the energy by less than ENERGY_TOL and itself by less than
# CORRECTION_TOL (max abs), Ha, both at the same physical energies (scgw_correction.correction_change)
SCGW_VERTEX_ENERGY_TOL = 1e-7
SCGW_VERTEX_CORRECTION_TOL = 1e-5
SCGW_VERTEX_MAX_BUILDS = 30
# A truncation of the vertex (window, rows, line_rank) is flagged when the eigenvalues on the two sides of its cut agree
# to this: natural occupations, or eigenvalues of W0 and of W~(0) in the orthonormal auxiliary metric
SCGW_VERTEX_DEGENERACY_TOL = 1e-8
# The same for rows and line_rank on ISDF factors, whose points do not have the symmetry of the molecule: above the
# splitting they give the degenerate pairs of W0 (up to 1e-6 on NH3, cc-pVDZ, grid accuracy G2)
SCGW_VERTEX_DEGENERACY_TOL_ISDF = 1e-5
# Discrete Lehmann representation (Kaye, Chen, Parcollet, PRB 105, 235115 (2022)), Base.utils.grids.lehmann:
# Gauss-Legendre points per panel of the pole-selection and fitting grids and per sub-interval of the exponential
# moments mu_m(x) = int_0^1 e^{-x s} s^m ds, which come from MU_POINTS Gauss-Legendre points below x = MU_SWITCH and
# from the upward recursion (stable for x > m) above it
DLR_PANEL_POINTS = 16
DLR_MU_POINTS = 48
DLR_MU_SWITCH = 30.0
# Running integrals over the panels take their columns in blocks whose (poles, panel nodes, columns) step holds about
# this many doubles (4 MiB), so the recursion runs in cache
DLR_RUNNING_BLOCK = 2 ** 19
# How far the localized orbitals at -k may be from the complex conjugates of those at k, as a deviation of their overlap
# matrix from a unitary one, and how large (Ha) the imaginary part of the BSE matrix may be in the basis that is real
# under time reversal (fragments.kpoint_pairs). What is dropped is antisymmetric, so it moves an eigenvalue by its
# square over a gap; a mean field that broke time reversal, or orbitals and integrals of two different runs, miss by
# orders of magnitude more. Also how far the span of the orbitals at a k-point equal to its own inverse may be from one
# closed under complex conjugation (linear_algebra.orthogonalization.real_span).
KPOINT_TIME_REVERSAL_TOL = 1e-6
# How far (Ha) the interactions (pp|rr) of zero momentum transfer in a set of k-point integrals may be from those of the
# mean field's own Gaussian fit for the integrals to count as that fit (Periodic.pbc_bse_operator). Two builds of one fit
# agree to the precision of the lattice sums, 1e-8 by default; a constant c per k-point moves them by N_k c, for a
# Madelung constant some tenths of a Ha.
GAUSSIAN_FIT_MATCH_TOL = 1e-6
# Self-consistent GW with k-points (Periodic.pbc_scgw); defaults of Numerics.pbc_scgw, which a run overrides.
# Inverse temperature in Ha^-1: at 1000 a 0.1 Ha gap keeps exp(-50) of thermal weight
PBC_SCGW_BETA = 1000.0
PBC_SCGW_MAX_CYCLE = 50
# Convergence on the Galitskii-Migdal energy (Ha per cell) and on max |delta D| in Lowdin-orthonormal orbitals
PBC_SCGW_ENERGY_TOL = 1e-7
PBC_SCGW_DENSITY_TOL = 1e-6
# mu is held while the electron count at it is off by less than this: every mu in a gap is the same fixed point up to
# the gauge e^{mu tau} of G(tau), and DIIS cannot mix two gauges
PBC_SCGW_COUNT_TOL = 1e-8
# Overlap eigenvectors at or below this eigenvalue carry no Green's function, pyscf's k-point SCF rule: such a
# direction carries the density-fitting error of every integral times the inverse eigenvalue
PBC_SCGW_LINDEP_TOL = 1e-6
# Shells of smallest nonzero |q| in the fit a + b|q|^2 of the inverse dielectric head to q -> 0, the fewest where it needs more
PBC_SCGW_HEAD_SHELLS = 2
# The fit (Periodic.pbc_head_limit), which in a crystal that is not cubic also resolves the direction of q, takes more shells
# until the absolute weights of a coefficient add up to no more than this; the two shells of a face-centred cubic mesh give 7
PBC_HEAD_AMPLIFICATION_MAX = 8.0
# Transfers whose lengths differ by less than this part of them are one shell. Far above the split of a star in a crystal that
# is symmetric to a few decimals (1e-5 bohr of 8: 1e-6), far below the step between the shells of a cubic mesh, 1/(2 n) for
# the n-th possible square of a length
PBC_HEAD_SHELL_TOL = 1e-4
# Relative strain of the dielectric tensor in the four-point derivative of its Madelung constant: the error of the step
# (1e-6 of the constant) and that of the Ewald sums over the step (1e-8 / 0.02) are both far below the fit's
PBC_HEAD_STRAIN_STEP = 0.02
# Two transfers are one up to a reciprocal lattice vector when their fractional coordinates agree to this
PBC_HEAD_IMAGE_TOL = 1e-6
# Empty stretch (bohr, 5 Angstrom) beside the van der Waals spheres of the atoms, along one or two lattice directions, beyond which
# a three-dimensional cell is taken for a slab or a wire with vacuum, and its q -> 0 head for that of a stack
PBC_HEAD_VACUUM_MAX = 9.45

# The largest weight Z that a root of the periodic one-shot G0W0 equation is accepted with, for a metal and with the q -> 0 head. The fit
# behind the head has weights of both signs, and so has the continuation from the imaginary axis for the levels of a metal, some eV from
# its Fermi level: Sigma_c has poles of negative residue, and Z can come out above 1. Such a root is taken only where
# none of Z in (0.5, 1] is found (`z_max` of `Solvers.qp_equation.SampledEquation`), before any satellite. With a bound of 1 the lowest
# level of bulk Al, Z = 1.05, was lost to a satellite 22 eV below it. A gap without the head keeps the bound 1.
PBC_QP_Z_MAX = 2.0
# DIIS on (F, Sigma_c(tau)): kept iterates, and plain steps before it starts
PBC_SCGW_DIIS_SIZE = 8
PBC_SCGW_DIIS_START = 2
# Band edges: the lowest fermionic points the continuation is fitted on; the eigenvectors of F it is made in on each
# side of mu; the broadening and step (Ha) of the scan for spectral peaks and the least weight of one
PBC_SCGW_NPADE = 30
PBC_SCGW_PEAK_WINDOW = 8
PBC_SCGW_PEAK_ETA = 2e-3
PBC_SCGW_PEAK_STEP = 5e-4
PBC_SCGW_PEAK_MIN_WEIGHT = 0.05
# The nested vertex cycle: max |change| (Ha) of a rebuilt correction at which it ends, and the most builds
PBC_SCGW_CORRECTION_TOL = 1e-6
PBC_SCGW_MAX_BUILDS = 30
# The route of its BSE, one of SCGW_VERTEX_SOLVERS
PBC_SCGW_VERTEX_SOLVER = 'dense'
# One-shot GWGammaInf with k-points (Periodic.pbc_dlin); defaults of Numerics.pbc_dlin, which a run overrides.
# Newton step (Ha) at which a quasiparticle root is converged, and the most steps
PBC_DLIN_ROOT_TOL = 1e-11
PBC_DLIN_ROOT_STEPS = 100
# eigenvalues of the quasiparticle matrix this close to a root (Ha) are one level
PBC_DLIN_SAME_LEVEL_TOL = 1e-6
# The second start of that Newton iteration solves the diagonal equation on its strongest poles, at most this many. Worst
# case, residues of both signs and no root of weight above 0.5: all N intervals between poles are solved, twice, with some
# 50 evaluations of N terms each, 100 N^2 = 4e8 terms and 2e5 array operations, some seconds per level (counted, not timed)
PBC_DLIN_START_POLES = 2000
# Ha; the poles left out enter as R d / (d^2 + this^2), d their distance from the level: at most R / (2 this) for one pole
PBC_DLIN_START_BROADENING = 1e-2
# The mesh symmetry is refused for a mean field that breaks it by more: energies of a level and of its image (Ha), and
# occupied-virtual elements of an operation. Integration grids and fitted integrals leave a few 1e-5
PBC_DLIN_SYMMETRY_BREAK_MAX = 1e-4
# The space-time subspace of the BSE: imaginary times in units of the inverse gap, candidate points (Bohr apart), rows of
# the random sketch over the dimension, its seed, and the smallest relative pivot of independent vectors
PBC_DLIN_TIME_POINTS = (0.0, 0.5, 1.0, 2.0, 4.0)
PBC_DLIN_SUBSPACE_SPACING = 0.6
PBC_DLIN_SKETCH_OVERSAMPLE = 1.25
PBC_DLIN_SKETCH_SEED = 7
PBC_DLIN_DEPENDENCE_MIN = 1e-12
# The screened exchange on points: candidates (Bohr apart), relative eigenvalue cutoff of the fit, working set (GB)
PBC_DLIN_EXCHANGE_SPACING = 0.4
PBC_DLIN_FIT_CUTOFF = 1e-12
# The largest relative error of the fitted factors that is not flagged. Measured on LiH 1x1x3 and Si 2x2x1, fit errors 3e-4 to
# 7e-2: the band edges move by 0.1 to 0.5 eV times the error of the fit, so by up to 5 meV here
PBC_DLIN_FIT_ERROR_MAX = 1e-2
PBC_DLIN_CONVOLUTION_GB = 8.0
