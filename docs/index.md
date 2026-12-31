# MBPTcode documentation

## Using it

- [Installation](installation.md) — dependencies, required and optional
- [Quick start](getting-started.md) — a first ADC(3) run
- [Threads, MPI and GPUs](parallel.md) — thread settings, the distributed ELPA
  eigensolve, the routes that divide their work over MPI ranks, the device of a
  run, and the memory a SLURM job hands the code
- [Basis sets from CP2K](basis-sets.md) — the aug-MOLOPT families and their RI
  tiers
- [Warnings, flags and refusals](warnings.md) — what the code does when a
  solver stops short, and where it says so
- [Tests](testing.md) — how to run them, what they hold the code to, the CI
  tiers
- [Source layout](layout.md) — the layers and where each part of the code
  lives

## Which feature for which question

| question | read | example |
|---|---|---|
| What does it cost to remove or add an electron? | [ADC](methods/adc.md), [GW](methods/gw.md) | `01`, `04` |
| Where does the molecule absorb? | [BSE](methods/bse.md), [ADC](methods/adc.md) | `11`, `19` |
| What does the excited molecule look like? | [Geometry optimization](methods/geometry-optimization.md) | `15`, `29` |
| Which treatment of the quasiparticles should I take, and how much depends on it? | [Quasiparticle schemes](methods/quasiparticle-schemes.md) | `27` |
| What does a solvent do to absorption and emission? | [Excited states in a solvent](methods/solvated-excited-states.md) | `28`, `29` |
| Is my geometry a minimum? What are its frequencies? | [Vibrations](methods/vibrations.md) | `16`, `30` |
| Which hand of a chiral molecule do I have? | [Vibrations](methods/vibrations.md#vibrational-circular-dichroism) | `31` |
| How fast are crossing, emission and decay in an emitter? | [Photophysics of an emitter](methods/photophysics.md) | command line |
| How fast do two triplets annihilate, or does a triplet hop? | [Triplet transfer and annihilation](methods/triplet-transfer-and-annihilation.md) | `33` |
| Can I avoid choosing a quasiparticle root? | [STEOM-GW-BSE](methods/steom.md), [the linearized scheme](methods/quasiparticle-schemes.md) | `32`, `27` |
| What are the gap and the excitons of a crystal? | [Crystals](methods/periodic.md) | `34` |
| Where are the levels of a metal, a slab or a molecule on a surface? | [Metals, slabs and molecules on surfaces](methods/periodic-metals-and-slabs.md) | `35`, `36` |
| Does my result depend on the mean field I started from? | [Self-consistent GW](methods/gw.md#fully-self-consistent-gw-on-finite-temperature-grids), [for crystals](methods/periodic-scgw.md) | `37` |
| How do I treat a strongly correlated active space? | [Downfolding](methods/downfolding.md) | `22`, `23` |
| How do I run on several nodes? | [Threads, MPI and GPUs](parallel.md) | `24` |

The numbers are the files in `examples/`.

## Methods

- [ADC](methods/adc.md) — Dyson IP/EA-ADC(2) to ADC(5) and excitation-energy
  ADC(2)/ADC(3), ADC(2) also on a GPU
- [GW and linear response](methods/gw.md) — G0W0, evGW and qsGW on three routes
  from O(N⁶) to O(N³), Casida/RPA, RPA correlation energies, static screening
- [BSE](methods/bse.md) — the Davidson Bethe-Salpeter equation on ISDF or
  density-fitted factors
- [Second-order BSE kernels](methods/second-order-bse.md) — BSE(2)@HF,
  BSE(2)@GW and BSE(1)@GF2 with the dBSE(2) dynamical correction
- [Low-scaling factorization](methods/isdf-low-scaling.md) — the separable RI
  (ISDF) behind the O(N³) routes and ISDF-J/K for the SCF
- [Environments](methods/environments.md) — polarizable-continuum screening,
  equilibrium solvation of charged states, an explicit polarizable shell, QM/MMPol embedding, empirical
  dispersion
- [Analytic nuclear gradients](methods/gradients.md) — dRPA, BSE@GW and
  ADC(2) gradients, with an adjoint for every continuation and environment
- [Quasiparticle schemes for excited states](methods/quasiparticle-schemes.md) — diagonal,
  switched, full and linearized schemes, the routes to the self-energy, the explicit set
- [Geometry optimization](methods/geometry-optimization.md) — relaxing any state, storing
  and resuming a walk, testing the minimum
- [Excited states in a solvent](methods/solvated-excited-states.md) — the self-consistent
  loop, the one-shot scheme, their forces
- [Vibrations](methods/vibrations.md) — Hessians in the gas phase and in a solvent,
  infrared intensities, vibrational circular dichroism
- [STEOM-GW-BSE](methods/steom.md) — excitation energies and forces from a similarity
  transformation
- [Potential-energy surfaces and properties](methods/properties.md) — geometry
  optimization, vibronic analysis, couplings, band shapes, rates and the
  photophysics command lines
- [Photophysics of an emitter](methods/photophysics.md) — the stages of a
  run, geometry walks, solvation schemes and the rate table
- [Triplet transfer and annihilation](methods/triplet-transfer-and-annihilation.md) —
  couplings and rates between molecules
- [Density matrices](methods/density-matrices.md) — MPn, GW and CC correlated
  1-RDMs
- [Coupled cluster](methods/coupled-cluster.md) — density-fitted CC2, EOM-CCSD,
  CCSDR(3), CC3 and multilevel CC3 excitation energies (CPU or GPU), CCSDT and
  EOM-CCSDT, and CCSDT/CCSDTQ as a solver for large active spaces
- [Downfolding](methods/downfolding.md) — static effective Hamiltonians of an
  active space from HF (CASCI) and RPA (bare, cRPA, cRPA_ph, mRPA) low-level
  methods on the casida, imaginary-frequency and space-time routes, optionally
  with the static environment self-energy Sigma^E, with the constant E_0;
  restricted and unrestricted (UHF/UKS) references
- [Finite temperature](methods/finite-temperature.md) — Matsubara-axis grids, the thermal cutoff and the intermediate representation
- [Crystals](methods/periodic.md) — k-point RPA, GW and BSE
- [Metals, slabs and molecules on surfaces](methods/periodic-metals-and-slabs.md) — Fermi
  level, quasiparticle Hamiltonian, screening of a layer, excitations of an adsorbate
- [Self-consistent GW for crystals](methods/periodic-scgw.md) — scGW, vertex corrections
