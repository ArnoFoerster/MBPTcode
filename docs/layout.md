# Source layout

The code is stacked in layers. A module may import from its own layer and the
layers below it, never from a layer above:

| layer | packages | what it holds |
|---|---|---|
| generators | `src/CodeGeneration` | the pdaggerq code generators: they may import any layer, and no runtime module imports them |
| physics | `src/photophysics` | composite runs of a molecule: rates, the staged TADF run, solvated spectra |
| properties | `src/properties`, `src/autograd_oracle` | geometry optimization, vibrations, couplings, band shapes: anything computed from a potential-energy surface; the torch reference for the GW-BSE forces |
| gradients | `src/gradients` and its `rpa/`, `gwbse/`, `adc/` | the surfaces and their analytic forces |
| electronic structure | `src/SingleReference`, `src/EffectiveHamiltonian`, `src/fragments` | the methods: ADC, CC, GW, BSE, linear response, ... |
| environments | `src/environments` | solvent continua, point charges, polarizable sites |
| foundation | `src/Base`, `src/Solvers` | the pySCF interface, numerical settings, factorizations, grids, eigensolvers |

Inside the gradient layer, `src/gradients` itself is the part every method
uses; `rpa/`, `gwbse/` and `adc/` hold one method each. `gwbse/` may import
`rpa/` (GW-BSE is built on RPA screening), and `adc/` imports neither and is
imported by neither. `src/SingleReference/Periodic` is used by no other
package. The code generators in `src/CodeGeneration` are never imported by the
code that runs a calculation. `tests/test_layering.py` checks all of these
rules on every module.

```
src/Base/                      the foundation
    numerics/                  numerics.py: the one Numerics object of a run
                               (grids, quadratures, solver settings);
                               constants.py: every named number
    pyscf/                     pyscf_interface.py (integrals, the mean field's
                               pieces), cc_run.py (running a pyscf coupled-cluster
                               object and flagging an unconverged run),
                               kpoint_mean_field.py (the orbitals of a
                               k-point mean field, without pyscf's
                               placeholder levels), spin_orbit_mean_field.py (the
                               two-electron spin-orbit mean-field operator),
                               scf_convergence.py, scaled_diis.py (the SCF
                               DIIS on its scaled DIIS matrix), dispersion.py
                               (empirical D3/D4), cphf.py (the CPHF /
                               Z-vector solve of the relaxed densities; the
                               gradient layer's multiplier solve is
                               gradients/multipliers.py)
    factorization/             separable_ri.py (ISDF / separable RI of the
                               ERIs, with its radii table in data/),
                               ao_product_fit.py (the fit on every AO
                               product and its pivoted points: LS-THC of
                               Parrish et al. with Matthews' selection,
                               used as the ISDF fit),
                               isdf_jk.py (ISDF Coulomb and exchange for the
                               SCF), isdf_exchange_guard.py (its converged
                               state checked against density-fitted
                               exchange), the distributed DF and ISDF builds
                               and the distributed DIIS,
                               sliced_factors.py, shell_runs.py (the
                               bounded runs of consecutive shells every
                               blocked integral pass is cut into),
                               test_sets.py (the replicated and the
                               row fit of each ISDF test set, chosen by
                               name), subspace_points.py (space-time
                               vectors drawn from an ISDF grid: the
                               particle-hole subspace of the space-time BSE)
    geometry/                  displaced geometries, body frames, Kabsch
    basis/                     CP2K's aug-MOLOPT orbital and RI sets, read at
                               run time (see basis-sets.md); the auxiliary
                               pairing rules and the per-element and per-atom
                               basis map
    utils/grids/               minimax and Gauss-Legendre imaginary-axis
                               grids, the time-frequency grid object,
                               finite-temperature (IR) grids, analytic
                               continuation, the exponential sum for 1/x
                               and 1/x^2 on one range (exponential_sum.py)
    utils/device.py            the device of a run (numerics.layout.device):
                               NumPy or CuPy arrays, copies, pinned host
                               buffers, fixed-order sums, the identity pins
                               are read under
    utils/contract.py          the one contraction entry point of the device
                               coupled-cluster codes
    utils/device_budget.py     one memory plan per run for device memory and
                               page-locked host memory
    utils/device_profile.py    a timing hook for contractions and kernel
                               launches (off by default, free when off)
    utils/transfer.py          a pool of pinned host buffers and a prefetcher
                               that streams blocks to the device in a known
                               read order
    utils/finite_difference.py the central-difference stencil and the
                               displaced evaluations it is taken from
    utils/linear_algebra/      matrix functions, orthogonalization, Krylov
                               solvers, the distributed ELPA eigensolve
    utils/parallel/            the MPI region (mpi_grid.py), independent
                               columns divided over the ranks
                               (shared_columns.py), thread pools, the memory
                               a job holds (memory.py)
    utils/record_compat.py     every rule for reading a record an earlier
                               form of the code wrote
    utils/record_io.py         JSON records and checkpoints, the code id a
                               record carries
    utils/timing.py            wall-clock seconds of a named stage,
                               accumulated into a dict
    declaration.py             GroundState, Excitation, ChargedExcitation,
                               QPStates: the physics a surface is asked for
    environment_seam.py        the one contract every route reads its
                               surroundings through
    numerical_flags.py         named numerical flags: a solver that stops
                               short warns and raises a flag, which the
                               function returning the record collects (see
                               warnings.md)
    orbital_spaces.py          the occupied/virtual split, the checked
                               occupied counts of a mean field, the
                               frozen-core count
    step_failed.py             StepFailed, which a walk catches to shorten a
                               step
src/Solvers/                   the quasiparticle root finder (one for every
                               route), the symmetric Davidson eigensolver,
                               DIIS
src/environments/              medium.py (a medium by name or by eps and
                               n^2, and the cavity conventions),
                               solvent_screening.py (PCM reaction field and
                               its adjoint), pcm_factorization.py and
                               pcm_derivatives.py (the cavity's cached solve
                               and nuclear derivatives),
                               pcm_second_derivatives.py (its curvature),
                               environment.py
                               (point charges, the solvation schemes),
                               split_equilibrium.py, reaction_field.py and
                               solvation_loop.py (state-specific solvation),
                               polarizable_sites.py, cppe_interface.py,
                               composite_environment.py,
                               protein_environment.py (a QM region and its
                               QM/MMPol surroundings from a PQR file)
src/SingleReference/
    ADC/                       charged (IP/EA) ADC; see ADC/__init__.py for
                               the map
    ADC/eeADC/                 excitation-energy ADC; `python -m
                               src.SingleReference.ADC.eeADC` runs the
                               vertical ADC(2) singlets and triplets of a
                               molecule
    CC/                        coupled cluster, one folder per method;
                               imports go drivers -> mlcc -> cc3 -> ccsd ->
                               cc2 -> dfbase, and ccsdt, ucc stand apart
    CC/drivers/                ee.py: CC2, its triples correction, EOM-CCSD,
                               CCSDR(3), CC3 and multilevel CC3 singlets and
                               triplets on density-fitted integrals (runner
                               tools/ee_cc3/run_cc2_triples.py); ip_ea.py:
                               ionization energies and electron affinities
                               by EOM-CCSDT, IP-UCC2 and IP-UCC3
    CC/dfbase/                 what the density-fitted models share: the
                               space, the Hamiltonian from the factors, GPU
                               arrays, packing, checkpoints
    CC/fno.py                  frozen natural virtuals for every truncated
                               coupled-cluster run: the virtual density of
                               the ground state and of each target state,
                               and the natural orbitals kept from it
    CC/cc2/, CC/ccsd/,         RI-CC2; DF CCSD and EOM-CCSD (RI-CCSD
    CC/cc3/, CC/mlcc/          kernel); CC3, its batched triples and the
                               triples corrections; multilevel CC3
    CC/ccsdt/                  CCSDT on four-index integrals: ground state,
                               Lambda, EOM-CCSDT (IP/EA/EE, host and GPU),
                               one-particle density, determinant check,
                               generated terms
    CC/ucc/                    ionization potentials and electron
                               affinities from unitary coupled cluster with
                               a commutator-truncated transform, on
                               generated equations: the non-Dyson cation
                               matrix, the Dyson form and the folded
                               self-energy
    DensityMatrix/             MPn, GW and CC correlated 1-RDMs
    EpsteinNesbet/             EN denominators and shifts
    GW/                        self-energy, the QP equation, the evGW and
                               qsGW loops, the window problem (f_ov and the
                               static update), the grid-subspace route's
                               self-energy in row form and its linearized
                               density (space_time_vertex.py), self-consistent
                               GW (scgw*.py) and its static and dynamical
                               vertex (scgw_vertex*.py), contour deformation and
                               sum-over-poles, the reaction field's shift,
                               the dense quasi-boson route
    LinearResponse/            Casida, RPA, the Casida Davidson, RPA
                               correlation energies, the Casida problem in
                               a grid subspace of space-time vectors
                               (space_time_subspace.py), the BSE(2) kernel,
                               pair_response.py (the response of the pairs
                               to electric, magnetic and nuclear
                               perturbations)
    BSE/                       solve.py: the BSE drivers (solve_bse,
                               solve_bse_isdf, solve_bse_df); the dense
                               quasi-boson BSE; the upfolded BSE; BSE(2) and
                               its quasiparticle sequences
    Periodic/                  k-point RPA, BSE and GW (see
                               methods/periodic.md); pbc_bse_operator.py is
                               the BSE at q = 0 that the fragment partition
                               and the spectral fold take, dense or, with
                               pbc_bse_action.py, without a matrix
    common/                    pieces several methods share: MP1 amplitudes,
                               ERI blocks, DF amplitudes
src/EffectiveHamiltonian/
    active_space.py            ActiveSpace: which canonical orbitals are
                               active, chosen by energy, irrep or population
    QDPT/                      active-space downfolding: generated MP2/MP3
                               diagram evaluators and the effective
                               Hamiltonian built from them
    solvers/                   the many-body solvers of g_eff: solve.py
                               (the dispatcher), backends.py (FCI, the
                               determinant basis, DMRG, coupled cluster),
                               determinants.py
    Downfolding/               static effective Hamiltonians of an active
                               space downfolded from HF or RPA (see
                               methods/downfolding.md); builds on
                               LinearResponse and GW
src/fragments/                 fragment-localized orbitals and the fragment
                               partition of any Hermitian singles operator
                               (GW-BSE, ADC(2): diabats, A_eff(Omega_0)),
                               spectral_fold.py (the same fold as a function
                               of energy, for pairs that form a continuum),
                               transfer.py (site-site couplings, triplet
                               transfer) and tta_coupling.py (the
                               charge-transfer-mediated triplet-pair
                               coupling of triplet-triplet annihilation);
                               kpoint_localization.py splits the orbitals of a
                               molecule on a surface at every k-point,
                               kpoint_pairs.py makes its electron-hole pairs
                               at q = 0 a real vector space;
                               metal_diabats.py makes the diabats of a
                               molecule on a metal, over the pairs of all bands
src/gradients/                 the method-neutral core: surface.py (the
                               PotentialEnergySurface base class and the
                               ingredients a property may ask of a surface),
                               the mean-field response and Z-vector,
                               derivative integrals (one-electron, DF, ISDF),
                               state and surface identity, state models and
                               the solvated surface with its analytic Hessian
                               (solvated_hessian.py), the force of a
                               density-fitted correlated energy, the
                               mean-field orbital couplings and the
                               fragment-diabatic gradient Lagrangian
    rpa/                       the dRPA ground state, the RPA screening
                               chain GW-BSE is built on, the metric of a
                               solvated singlet's exchange and its derivatives
                               (dressed_exchange.py), and the magnetic
                               curvature of its action (magnetic_curvature.py
                               on the chains, berry_curvature.py dense)
    gwbse/                     GW-BSE forces: the excited-state chain, the
                               quasiparticle set, the adjoints of each
                               continuation, the state manifold, derivative
                               couplings, element_derivative.py (the
                               amplitude response of an element between
                               two roots), the fragment BSE, and
                               surface_factory.py, the one entry point
                               (potential_energy_surface); and
                               one_shot_solvation.py, a state-specific
                               solvent energy without a loop, with its
                               force in one_shot_force.py
    adc/                       ADC(2) forces, the ADC(2) state model, the
                               ADC(2) spectrum of one geometry and the
                               derivative couplings between its roots
src/properties/                optimize.py (walks, refreeze), vibronic.py,
                               hessian.py, mode_hessian.py (force constants
                               along chosen normal modes), curvilinear.py
                               (displacements and the Duschinsky
                               matrix in valence internal coordinates),
                               conformers.py, ring_conformers.py,
                               conformer_weights.py, torsion_scan.py,
                               spin_orbit.py,
                               spin_vibronic.py, adc2_spin_vibronic.py
                               (the ADC(2) derivative of a spin-orbit
                               element, complete or by paths), nonadiabatic.py,
                               characters.py, band_shape.py,
                               duschinsky.py (bands with Duschinsky
                               rotation and frequency change from two
                               supplied Hessians), herzberg_teller.py
                               (dmu/dq intensity), vcd.py (infrared
                               intensities and vibrational circular
                               dichroism), franck_condon.py,
                               transition_moments.py, excitations.py (vertical
                               and adiabatic energies from one SurfaceSpec),
                               state_moments.py (dipoles between two
                               excited states)
src/photophysics/              rates.py (golden-rule and Marcus rates, the
                               rate table), rate_chain.py (ISC and RISC
                               of any method's minima on the full model and
                               each of its ablations), forster.py (Förster
                               transfer and annihilation rates and radii),
                               transfer_rates.py (rates of triplet transfer
                               and triplet-triplet annihilation between
                               molecules) and the composite runs: the
                               staged TADF run (`python -m src.photophysics`,
                               and `python -m src.photophysics rates` for a
                               T1 walked in a store of its own, with
                               duschinsky_rates.py beside the table)
                               and the gas and continuum absorption, emission
                               and adiabatic energies (`python -m
                               src.photophysics solvated`)
src/autograd_oracle/           an optional torch reference for the GW-BSE
                               forces, used by the tests only
src/CodeGeneration/            the pdaggerq code generators (see
                               installation.md)
src/CodeGeneration/generate_ee_cc3_terms.py
                               the EE-CC3 term lists (pdaggerq)
src/CodeGeneration/ucc/        the unitary coupled-cluster generator: its own
                               commutator engine, spin integration and sigma
                               emitter, no pdaggerq
tools/ci/                      the test tiers the CI runs (see testing.md)
```

A checkpoint written before this layout names its classes by their old
modules; `src/Base/utils/record_names.json` maps them to the new ones, so old
checkpoints still load.
