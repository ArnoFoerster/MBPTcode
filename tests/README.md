# Tests

A test file is a pytest file or a script, as its line in the CI tier lists
(`tools/ci/fast.txt`, `slow.txt`, `heavy.txt`, `triage.txt`) says; every
`test_*.py` is in exactly one of them (`test_conventions.py` checks it). A
script has a `__main__` block and no `test_*` function, so pytest collects
nothing from it and `tools/ci/run_tier.py` runs it as `python tests/<file>`:
it runs its calculations, prints a verdict per check and exits non-zero if any
of them failed. Most pytest files run as a script too:

```bash
python tests/test_adc3.py
```

Read the exit code: a script that prints `FAILURES DETECTED` is telling you
something a green summary line would not. Under pytest, a file whose checks
take the molecule or mean field its `__main__` builds names them `check_*`,
moves the `__main__` body into `run()`, and has one argument-free `test_*`
that asserts `run()`; a `test_*` function never takes an argument no fixture
supplies and never returns its verdict. `test_conventions.py` fails on either,
and `conftest.py` makes pytest's warning about a returned value an error.
`conftest.py` also puts the repository root on `sys.path`, so a bare `pytest`
or a run from `tests/` imports `src` and `tests` as `python -m pytest` from
the root does (`test_collects_without_pythonpath.py`).

`test_imports.py` is the cheap one to run first: it imports every module under
`src/` in about a second and separates a missing `src.` module from a missing
optional third-party one.

## What covers what

| area | tests |
|---|---|
| imports (also from `tests/` without PYTHONPATH), constants, interfaces; the gradient layer below the property layer; module paths named in comments and docstrings | `test_imports`, `test_constants_registry`, `test_base`, `test_layering`, `test_text_names_resolve`, `test_collects_without_pythonpath` |
| a numerical fallback warns with its own class and leaves a named flag | `test_numerical_flags` |
| thread and memory policy | `test_blas_single_threaded`, `test_allocation_memory` |
| basis sets read from CP2K | `test_cp2k_basis` |
| a per-element or per-atom basis on the photophysics route: the map and its atom labels, each key's auxiliary sets and grid row, a grid level on a map, the stamps and resume refusals, a uniform map bitwise the plain name and a per-atom map bitwise its per-element map, the S1 force of a hybrid basis against its energy | `test_hybrid_basis` |
| the shared symmetric Davidson; its certificate that the converged set is the lowest | `test_davidson_symmetric`, `test_davidson_lowest_certificate` |
| active-space solvers: FCI, the determinant basis and DMRG on one interface; CCSDT and CCSDTQ against FCI, on a downfolded Hamiltonian and on a vertex without real-orbital symmetry, and their refusals | `test_active_space_solver`, `test_active_space_cc`, `test_qdpt_perturbative` |
| active-space solvers on a spin-resolved Hamiltonian (different α and β blocks, an unrestricted reference): `'pyscf_fci'` through `fci.direct_uhf` at (N_α, N_β) against pyscf's UCASCI (equal core counts) and against the determinant-basis diagonalization of the spin-orbital form (N_α = N_β, unequal core counts); ⟨S²⟩ of the whole molecule's state from the α–β overlaps (0 and 2 for broken-symmetry H2 with every orbital active, the UHF value for an active space of occupied orbitals, nothing without the overlaps); the empty space, `nroots` above the sector's size, `symmetrize`; the refusals of the other backends and forms | `test_active_space_solver_unrestricted` |
| one screened interaction for the two spins of an unrestricted reference (OH): its time grid, the GW stage that hands it on, the BSE action it dresses | `test_open_shell_screening` |
| the imaginary-axis dRPA correlation energy for two spin channels (an unrestricted reference) on density-fitted UHF mean fields (OH radical, triplet CH2): against the plasmon formula on the same factors (minimax and Gauss–Legendre grids) and pyscf's URPA on the same fit; Z(iω) as the sum of the two spins' responses; a closed shell given as two equal channels is the restricted energy; the energy grid and the grid and poles of the fit of W over the transition range of both spins (`response_range`); the same energy in imaginary time on separable (ISDF) factors with one collocation per spin (OH/cc-pVDZ, density-fitted UHF, G1 grid) against the plasmon formula on those factors, the closed shell against the restricted function, and the static (ω = 0) grid of two spins | `test_rpa_energy_unrestricted` |
| RPA/HF downfolding: the E_0 terms and the `Energies` record (the all-environment HF energy, E_HF,ee[ṽ], the Σ^E exchange term and Σ̄ trace against the spin-orbital oracle with two different spin channels, the `dc` modes, the reference-determinant energy E_HF + E_c[v] − E_c^A); the two-step driver with `method='hf'` against CASCI (RHF, PBE, PBE0, non-contiguous, density-fitted orbitals, spin-orbital packing) and FCI, its `space` record, and its refusals (open-shell ROHF, solvent, foreign active space, unknown method or option, Σ̄ with `dc='full'`, blocks of a method that do not fit the reference (one channel restricted, two unrestricted), more than one MPI rank); `method='rpa'` on casida (bare, crpa, crpa_ph): the reference determinant E_HF + E_c[v] − E_c^A[v_eff], all orbitals active (the E_c pair cancels, FCI, PBE = HF orbitals), the empty active space E_0 = E_HF + E_c[v] (fitted and exact integrals), 'bare' = CASCI + the E_c pair, crpa_ph leaves E_HF,ee[ṽ] = 0, the crpa static defect zero (also density-fitted), the `diagnostics` keyword, the `screening`/`sigma` refusals, one low-level result for many calls; with `sigma='srg'`/`'averaged'` (Hartree-only double counting, the exchange term and −Tr[Σ̄γ] in E_0): the reference determinant unchanged by the switch (real Σ̄ and Σ̄ forced to 0, every screening), crpa_ph without exchange term and h_eff = f + Σ̄, all active = FCI, empty active space, the E_0 terms of both forms equal at s = ∞, `method='hf'` refusing `sigma` | `test_downfolding_energy` |
| RPA/HF downfolding: the general layer imports no method code, the driver takes only the `LOW_LEVEL` registry, the keyword-choice helper (either spelling of a choice with '_' or '-') | `test_downfolding_layout` |
| RPA/HF downfolding: the pair and particle-hole masks of an active space (the refusal of a cut degenerate pair is tested with `ActiveSpace`, in `test_active_space`) | `test_downfolding_masks` |
| RPA/HF downfolding: the paper's SI as reference data (`tests/data/downfolding_paper_si.json`): H2/cc-pVTZ on HF and PBE orbitals and N2/cc-pVDZ, all environment, (1,1)/(3,3) for bare, crpa, crpa_ph, mrpa and all active, every SI column against AMS (the column mapping in the module docstring; trW − trV on every row, the absolute traces skipped where the H2 overlap is near-singular); the SI's own column sum; PBE0 orbitals give the HF energy expression; benzene on the QUEST geometry: the (6,6) Frobenius norms of ṽ (crpa, crpa_ph, mrpa) and the (10,10) Ω^R list from the oracle's deleted problem against the SI, mRPA within 20% of cRPA_ph; the PySCF prototype's per-element pins (`tests/data/downfolding_prototype_pins.json`, ethylene (2,2) and benzene (6,6) pi, cc-pVDZ HF, bare/crpa/crpa_ph, on the prototype's own orbitals): v_eff, f, t^DC, h_eff, the lowest singlet and triplet excitations and the CAS energy (root − E_0) | `test_downfolding_reference` |
| RPA/HF downfolding: the imagfrequency route against casida on the same three-index object (RHF and PBE without density fitting, a density-fitted RHF): the full RPA is the imaginary-axis energy with its minimax grid and P(0) = χ0(0) kept, also on a wide particle-hole window (HCl); the active-pair factors and P^A(0); ṽ by P − P^A and Dyson per element (contiguous, non-contiguous, no active virtual), the naive W − W^A missing it; the E_c pair on one quadrature cancelling with every orbital active (also on the coarsest grid, where the quadrature error shows); every `Energies` field, h_eff, v_eff and FCI against casida; with Σ^E ('srg' at s = ∞, 'averaged') Σ̄^E, E_0 and FCI against casida; the crpa static defect zero; the `'ec_active_casida'` diagnostic; one low-level result for many calls; the mRPA, `screened_residues` and df=False refusals pointing to casida. The space-time route (ISDF factors on the G1 grid, NH3/cc-pVDZ HF and PBE0 against casida on the RI factors, water/cc-pVDZ all active): the cached factors, static grid with P(0) = 1 − W(0)^-1 and energy grid; P − P^A exactly zero and ṽ zero with every orbital active; the active-pair factors and P^A(0) on the static grid; the all-active E_c pair through the energy's own τ→ω transform, also on a coarse grid; ṽ, every `Energies` field, h_eff, v_eff and FCI against casida to the ISDF error; the crpa static defect zero; one low-level result for many calls; with Σ^E ('srg' at s = ∞, 'averaged') Σ̄^E against casida, and every `Energies` field, E_0, h_eff and FCI against casida and imagfrequency, the 'sigma_continuation' and 'sigma_poles' records; the mRPA, df=False and missing-grid refusals, Σ^E near the poles computed with a warning pointing to casida, `environment_self_energy_samples` refused on casida | `test_downfolding_routes` |
| RPA/HF downfolding: the static environment self-energy Σ̄^E on casida (`environment_self_energy`): with r over every orbital, 'srg' and 'averaged' are the qsGW kernel's SRG and mode A (`static_self_energy_matrix`), which pins the restricted √2 of the residues of W; on the environment both against the oracle's Eq. 44 and Eq. 12 (contiguous and non-contiguous); the s = ∞ diagonals agree; Eq. 42 is Re S^E at one complex frequency per element; the SRG damping bound against s = ∞; the pole-free window and the 'averaged' warning near or outside it (a high virtual made active; the margin's s), 'srg' finite there, a Σ̄ that is not finite refused; the prototype's Σ̄ on its own orbitals; the `downfolding` numerics section and its refusals; a term of Eq. 44 exactly at a pole is 0; the 'sigma_poles' diagnostic (window, pole distances, Z_t against the oracle's S^E, s, the SRG damping) and its warning on the near-pole space only; 'srg' smooth along a scan through a pole crossing. On imagfrequency: the Padé error alone (exact casida S^E through the continuation, water and benzene (6,6)); S^E(μ + iω) from the Lorentzian fit of W against the casida pole sum, W cached; Ω_min by a Lanczos iteration that builds no Casida problem, against casida (two and three pairs, one pair, N2 in symmetry-adapted orbitals, whose lowest root an equal-weight start vector misses), an iteration that does not finish replaced by the gap bound with its flag; both forms warning near the poles, pointing to casida; the continuation margin near the window's edge (quiet just outside, meeting 1e-4; warning just inside; missing 1e-4 there); `environment_self_energy_samples` refused on casida (fitted or exact integrals), pointing to imagfrequency and space-time; the 'sigma_continuation' diagnostic and its warning; benzene (6,6) Σ̄^E against casida. On space-time: S^E sampled as on imagfrequency (the Lorentzian fit of W on the ISDF factors) against the Casida pole sum on the same factors, also for virtuals far from the gap, the 0.26 Ha margin near the edge, W cached; Ω_min on the ISDF v through the collocation, against the dense problem on the same factors and against casida | `test_downfolding_sigma` |
| RPA/HF downfolding: the exact active integrals (`active_eri`, alpha-beta index convention), v_eff = v + vtilde (`effective_interaction`) and the driver's packing of g_eff (`pack`), spin-free and spin-orbital, against FCI; the empty active space and the copy on packing; two spin channels packed as the per-spin blocks (h_α, h_β), (αα, αβ, ββ) or as interleaved spin orbitals, never collapsed when equal; the full RPA of `method='rpa'` on the casida route (E_RPA,corr against the numpy dRPA oracle on exact and fitted integrals, the X+Y normalization (A+B)^-1, the Casida pair order against `active_pair_mask`, the mode and option refusals); the cRPA correction of an active space by deletion and Cholesky against the oracle's pole sum, the paper's literal zeroing of A±B (and not zeroing A+B alone), its symmetry and sign, cRPA_ph, 'bare', all orbitals active and no active pair, the screening refusals; cRPA against the spin-orbital cRPA oracle; E_c^A[v_eff] and the static defect |W(0) − W^A[v_eff](0)| against the oracle; mRPA (Scott and Booth Eq. 5) against the spin-orbital oracle (exact and fitted integrals), its spin independence (same-spin = opposite-spin blocks), ph elements only, the active dRPA with v_eff reproducing the projected zeroth moment, zero with every orbital active, the reference determinant and Σ^E with a zero exchange term | `test_downfolding_two_body` |
| RPA/HF downfolding from an unrestricted reference (UHF/UKS, two spin channels, a pair of active spaces): `method='hf'` against pyscf's UCASCI (OH radical, triplet CH2; equal cores, contiguous), against FCI in restricted orbitals with every orbital active (broken-symmetry H2, OH/STO-3G), against the UHF energy and the HF expression on a UKS determinant with no orbital active, block by block against the spin-orbital oracle (different non-contiguous index sets per spin, N^A_α ≠ N^A_β; the reference determinant has the UHF energy), against the restricted result on `to_uhf()` orbitals, and `fci.direct_uhf` against the determinant-basis solver for unequal cores; the spin-orbital form is the interleaved per-spin blocks; `space['spin_overlap']` and ⟨S²⟩ of the UHF determinant through `solve`; `unrestricted_from_counts`; the refusals (one `ActiveSpace` with UHF, a pair with RHF, unequal sizes, a space built with the other spin's counts, open-shell ROHF, a non-aufbau occupation in one spin, a cut degenerate pair in one spin, each naming the spin); the oracle's two-spin spin-orbital RPA functions against its restricted ones on a closed shell (E_c, W(0) − v, cRPA, mRPA, Σ̄^E in both forms); `method='rpa'` on casida against that oracle (OH radical, triplet CH2; the exact integrals as four-index blocks and as their exact three-index factors, and OH on a density-fitted UHF against the oracle on that fit, where v_eff keeps the exact bare v and the reference determinant the exact HF expression; spaces with different non-contiguous orbitals per spin, N^A_α ≠ N^A_β, unequal cores, a channel without an active pair, no active pair): the full two-spin RPA (E_c, Ω, X+Y on the stacked pairs; pyscf's URPA on the same density fit), ṽ for bare, crpa and crpa_ph in the three blocks, E_c^A and the static defect (zero for crpa), the residues of W and Σ̄^E per spin ('srg', 'averaged'), the pole-free window per spin, the near-pole and damping warnings naming the spin; through the driver: the closed-shell limit against the restricted H_eff (every screening and Σ^E form), the reference-determinant identity E_UHF + E_c − E_c^A, every block of H_eff against the oracle, all orbitals active = FCI, no orbital active = E_UHF + E_c, a UKS reference (PBE0), the diagnostics as pairs where per spin; mRPA for two spins: against the oracle, the active RPA with v_eff reproducing the full RPA's zeroth moment on the active pairs, zero with every orbital active and without an active pair, the restricted correction in all three blocks on a closed shell (same-spin and opposite-spin blocks different for OH), the reference-determinant identity; a spin without occupied orbitals (triplet H2) with exact and factorized integrals, and a reference without any particle-hole pair; the refusal of fractional occupations | `test_downfolding_unrestricted` |
| RPA downfolding from an unrestricted reference on the imagfrequency route against casida on the same factors, the mean field's own density fit (density-fitted UHF: OH radical, triplet CH2): the full RPA is the two-spin imaginary-axis energy with its grid and P(0) = χ0_α(0) + χ0_β(0) kept; ṽ by P − P^A and one Dyson step per element in the three blocks (asymmetric spaces, a channel without an active pair, no active pair), the active-pair factors and P^A(0) of both spins; the E_c pair on one quadrature cancelling with every orbital active (also on the coarsest grid); every `Energies` field, h_eff, v_eff and the FCI energy against casida; the static defect; the `'ec_active_casida'` diagnostic; Ω_min of the two-spin problem against casida, with no Casida matrix built, and when the iteration does not finish its lower bound, the smallest orbital-energy gap, with the flag `'sigma_pole_window_bound'` on every use; with Σ^E: S^E of each spin on the Padé nodes along that spin's own mid-gap line against the oracle's pole sum on the fitted v, Σ̄^E ('srg' at s = ∞, 'averaged'), E_0 and FCI against casida, the records as pairs (window, pole distances, Z, continuation spread), the near-pole and continuation warnings naming the spin, the closed-shell limit against the restricted route; mRPA and the residues staying casida only; the space-time route (density-fitted UHF of OH and triplet CH2 in cc-pVDZ, ISDF factors with one collocation per spin on the G1 grid) against casida on the SAME ISDF factors: the full RPA with its static and energy grids over both spins and P(0), the active part cancelling exactly with every orbital active (also on a coarse grid), the active-pair factors and P^A(0) per spin, ṽ, every `Energies` field, h_eff, v_eff, FCI and Ω_min, S^E on the Padé nodes against the pole sum, Σ̄^E, the near-pole warning naming the spin, the closed-shell limit against the restricted route, the row-fit realization refused; space-time against casida on the mean field's ordinary density fit, where the difference is the ISDF fit's own error, per spin block (bare v, ṽ, h_eff, Σ̄^E, E_c and FCI); a reference with a spin without occupied or virtual orbitals (triplet H2) runs on casida and is refused on the numerical routes, naming the spin | `test_downfolding_unrestricted_routes` |
| RPA/HF downfolding: the one-body term (core Fock on exact J/K, the Hartree/exchange split of the double counting, the `dc` modes) against the spatial formulas and, with two different spin channels, the spin-orbital oracle; no Hartree double counting from a particle-hole-only ṽ | `test_downfolding_one_body` |
| ADC solvers | `test_adc3`, `test_adc3_restricted`, `test_adc2x_df`, `test_adc3_df_memory_fix`, `test_spin_adapt`, `test_screened_adc2x`, `test_downfolded_seeds`, `test_unrestricted_neon`, `test_bn_unrestricted_excitations` |
| the semicanonical reference: F = h + J - K/2 from the mean field's own integrals, its occupied-virtual block | `test_semicanonical_mean_field_jk` |
| Epstein–Nesbet and static corrections | `test_uhf_static_correction_df`, `test_uhf_ccsd_static_correction`, `test_amplitudes_consistency` |
| coupled cluster | `test_restricted_ccsdt`, `test_ccsdt_lambda`, `test_ccsdt_density_matrix`, `test_eom_ccsdt`, `test_cc_polarizability`, `test_ip_ucc` (IP-UCC against a determinant-space oracle and full CI, Ne), `test_ip_ucc_water` (the same on water, heavy), `test_ucc_cache` (the UCC equation cache and generator), `test_ip_ucc_restricted` (restricted IP-UCC against the spin-orbital form), `test_ucc_spin_mirrors` (the spin-flip mirrors of the restricted amplitudes at ranks 2-4), `test_ip_ucc_pins` (Ne/aug-cc-pVDZ IP-UCCSD and IP-UCC2 pins and the SupInf records), `test_dyson_ucc` (Dyson-form UCC against a determinant-space Dyson oracle and full CI), `test_ucc_folded` (the folded UCC self-energy in pole form), `test_ucc_pole_form` (its diagonal roots on random one-orbital pole forms), `test_dyson_ucc_pins` (Ne/aug-cc-pVDZ Dyson-UCC pins and the SupInf records), `test_ip_ucc2` (IP-UCC2 against pyscf MP2 and IP-ADC(2), and its solver contract), `test_ee_cc3_df` (density-fitted CC2, triples corrections, EOM-CCSD, CCSDR(3) and CC3 singlets and triplets against stored-triples reference values and pyscf EOM-CCSD, EOM-CCSD, CCSDR(3) with its ground-state T3 feedback and CC3 against a determinant-space oracle (`tests/cc3_determinant_oracle.py`, H2O/STO-3G), simulated MPI ranks, frozen natural virtuals, method refusals, checkpoint resume), `test_cc3_kernels` (the spin-adapted singlet and spin-block triplet triples kernels against the generated term lists), `test_ee_cc3_terms_generated` (the generator reproduces the committed EE-CC3 term lists), `test_diis_restart` (a failed DIIS extrapolation in the CC2 ground state, on the bordered matrix recorded at the S64 hps failure, takes the plain step and restarts the history; the ground state converges to the energy without the failure), `test_cc2_root_runaway` (a CC2 root finish deflated past the lowest doubles pole is dropped and flagged, not overflowed to NaN; the search goes on to the next root) |
| `EOMCC` keeps the Numerics it was constructed with: `kernel(numerics=...)` takes that Numerics, an equal one or None, and refuses another with a `NumericsMismatch` that names the differing fields | `test_eom_kernel_numerics` |
| the device building blocks of the coupled-cluster codes: the one contraction entry point and its profiling hook, the memory plan of a run's device and pinned host memory, the pinned pool and block prefetcher (the last two also on a GPU where one is present) | `test_contract`, `test_device_budget`, `test_transfer` |
| frozen natural virtuals, one module (`SingleReference/CC/fno.py`): the density of the ground state and of each target state, forced orbitals, irrep blocks, and the plain path bit for bit the EE-CC3 truncation | `test_fno` |
| the device of a run (`numerics.layout.device`): the layer itself and the GPU eigensolve; the ADC(2) walk on a device (the folded product, the relaxed density's tiles and the orbital-response kernel, at every rank count); EE-CC3 triples and CCSDT on a device, each against the host path (the array module is NumPy where there is no GPU, so the logic of the device branch is checked everywhere and the GPU's own arithmetic where one is present) | `test_device`, `test_eigh_device`, `test_ee_adc_gpu_walk`, `test_ee_ri_fold_device`, `test_response_kernel_device`, `test_cc3_gpu`, `test_rccsdt_device`, `test_eom_ccsdt_device`, `test_rccsdt_device_pyscf_names` (the device RCCSDT module imports on a pyscf without some rccsdt routines it calls, and its route refuses by name) |
| vertex-corrected scGW: the static and dynamical GWGammaInf self-energy of a dressed G against the Casida route and an independent dense program, its two solvers, truncations and ranks; the nested cycle, its fixed point, checkpoint and refusals | `test_scgw_vertex_self_energy`, `test_scgw_vertex_cycle` |
| the python blocks of the feature pages in `docs/methods` and the examples `27` to `37` run and print what the pages quote | `test_docs_feature_examples` |
| a self-energy of one's own in the scGW cycle (`SelfEnergyCorrection`), second-order exchange as the example: against the sum over orbitals, the equation of its fixed point, both ways to rebuild it, a large one that does not settle when held, checkpoint, ranks, refusals | `test_scgw_correction` |
| GW density matrix | `test_gw_density_none`, `test_gw_density_dyson`, `test_gw_density_zvector` (all routes, per relaxation), `test_gw_density_relaxation`, `test_gw_density_quadrature`, `test_gw_density_keywords` (what the call accepts and refuses), `test_gw_density_imagfrequency`, `test_gw_density_space_time`, `test_gw_density_vertex` (the GWGammaInf density of the Casida route against its imaginary-axis integral) |
| MPn densities and Laplace | `test_mp2_density_matrix`, `test_mp3_density_matrix`, `test_mp2_density_df`, `test_mp3_density_df`, `test_mpn_density_restricted`, `test_mpn_density_unrestricted`, `test_mp4_laplace_restricted` |
| response derivatives (finite field) | `test_mp3_finite_field`, `test_uhf_mp2_relaxed_finite_field` |
| GW self-energy and QP equation | `test_window_qp` (the window matrix equation and its settings), `test_fov_mode_casida` (the window problem, f_ov and the static update, on the Casida route: the one-shot static self-energy, refusals), `test_fov_mode_routes` (the same problem through the Casida, imaginary-frequency and space-time routes), `test_fov_mode_dyson` (the static update by the Dyson G solved once), `test_space_time_subspace` (the grid-subspace route of mode='space-time': the vertex and BSE screening in the span of space-time vectors, equal to the Casida route with every grid point; its blocks, settings and refusals), `test_space_time_subspace_alkane` (the same route on octane at the default ratio against the Casida route, slow), `test_space_time_oneshot` (the window problem on the grid-subspace route: row-form amplitudes, the linearized density by exponential sums, the deterministic fit, equal to the Casida route with every grid point), `test_space_time_oneshot_restart` (the points file and the restart of that density across orbital gauges and ranks), `test_space_time_oneshot_alkane` (its one-shot on octane at the default ratio, slow), `test_self_energy_formulas`, `test_unrestricted_psd_triplets`, `test_unrestricted_spin_flip_open_shell`, `test_tdhf_vertex_is_bare`, `test_self_energy_diagonal_batch`, `test_self_energy_mode_matrix`, `test_analytical_continuation`, `test_construct_4d_w_rpa`, `test_rpa_correlation_energy`, `test_static_exchange_reuse` |
| eigenvalue self-consistency | `test_evgw` |
| imaginary axis and time | `test_imaginary_axis_gw`, `test_imaginary_axis_gw_dft`, `test_mpi_grid_distribution`, `test_screening_frequency_grid` |
| ISDF factorization | `test_frame_sign_convention`, `test_grid_radii_optimizer`, `test_isdf_fit_timings`, `test_separable_factors_grid_keywords`, `test_isdf_grid_keywords`, `test_level_pivot_floor`, `test_metric_root_cache`, `test_isdf_one_grid_call`, `test_isdf_refuses_cartesian`, `test_ao_product_fit` |
| grids | `test_dyson_ir` (the Dyson G and its density on the fermionic IR grid), `test_grids`, `test_tau_target_reaches_every_grid` (one accuracy for the time grids of a GW-BSE surface), `test_minimax_tau_grid`, `test_minimax_inverse_square` (1/x^2 over a GW density's range), `test_exponential_sum` (the tabulated exponential sum for 1/x and 1/x^2: its bar, size rule and positive weights, and the subspace's node count), `test_time_frequency_grid`, `test_matsubara_ir` |
| BSE | `test_davidson_casida`, `test_davidson_isdf_bse`, `test_davidson_benzene_bse`, `test_bse_df_driver`, `test_bse_screening_energies`, `test_davidson_triplet`, `test_tda_lowest_roots`, `test_casida_normalization`, `test_davidson_residual_floor`, `test_davidson_small_pair_space`, `test_casida_subspace_eigen`, `test_davidson_timings`, `test_davidson_preconditioner`, `test_probe_after_davidson`, `test_davidson_trial_space`, `test_davidson_force_policy`, `test_davidson_one_body_lockstep`, `test_qp_hamiltonian_group_span`, `test_qp_hamiltonian_large_group`, `test_bse_force_residual_tolerance`, `test_davidson_warm_start` |
| a Casida problem with an imaginary root ((A - B) positive definite, (A + B) not) is refused as one in the matrix-free solve, never returned as its real roots above it nor reported as a numerical breakdown; a stable problem's failed projection stays a numerical breakdown | `test_casida_imaginary_root` |
| BSE(2), the second-order kernel of van Hoegaerden and Foerster: the tiled DF kernel against its dense table, the dBSE(2) step, QuAcK on the same input, the kernel without its ring terms (`rings=False`) against the dense table and the explicit ring sum, W0 in the first order without them (`first_order='screened', rings=False`) | `test_second_order_bse` |
| the quasiparticle sequences feeding BSE(2) (AMS's cycles and graphical root rule): the rule on model self-energies, the cycles against `calc_qp_energy`, `second_order_bse` on a named sequence, also with the TDA in its final BSE(2) only (`qp_tda=False`) | `test_second_order_qp` |
| environment and solvent | `test_environment`, `test_solvent_screening`, `test_ground_state_cavity_check`, `test_solvent_mean_field`, `test_reaction_field`, `test_pcm_cavity_blocks`, `test_pcm_cavity_tiles`, `test_rank_memory`, `test_solvated_ground_surface` |
| the one-shot state-specific solvent energy (`gradients.gwbse.one_shot_solvation`): its limits (no medium, no screening, one pure amplitude against Eq. (18) and the direct term), its record and refusals; its remainders against the converged loop in a weak continuum; separable against fitted factors and one rank against three (all slow) | `test_one_shot_solvation`, `test_one_shot_weak_continuum`, `test_one_shot_realizations` |
| the force of that scheme (`gradients.gwbse.one_shot_force`): the term's adjoints and the full BSE's amplitude response on matrices, against differences and against the sum over every root (fast); the force against differences of the energy, S1 and T1, full and Tamm-Dancoff, pole model and continued self-energy, with another state close by; no medium, one self-energy build a step, a rebuilt and a restored surface; three ranks against one; the walks of a photophysics run and their restart (slow) | `test_one_shot_force_pieces`, `test_one_shot_force`, `test_one_shot_force_ranks`, `test_one_shot_walks` |
| that scheme on the dRPA ground state: the force of S0, S1 and T1 against differences of the energy, in toluene and in a strongly polar continuum, on the fitted and the interpolated exchange; no medium; the ground state's own surface; the double-counting skeleton without its shared terms (slow); its cross term, the correction in the charges the excitation moves, against that correction evaluated by the state model, and with the pieces the scheme leaves out against the converged loops in a weak continuum, S1, T1 and their gap (slow) | `test_one_shot_drpa_ground`, `test_one_shot_cross_term` |
| any medium by eps and n^2, the cavity conventions, their records and resume keys, the gas limit and forces in such a medium | `test_host_medium`, `test_host_medium_loops` (slow) |
| a relaxed excited state in equilibrium with its solvent: full and split equilibrium, the dRPA ground state in both modes | `test_relaxed_equilibrium_solvation`, `test_split_equilibrium`, `test_drpa_equilibrium_solvation` |
| a solvation loop that rebuilds its chain carries the quasiparticle roots of the chain before (`solvent.loop_qp_branch`): 'refit' (the default) leaves every identity as it was, 'carried' follows each orbital's root across rebuilds, flags a carried root kept off the largest weight or lost, and is refused where a force may be taken | `test_loop_qp_branch_carried` |
| a resumed GW-BSE walk divides the fit of its restored reference over the ranks and drops it, a refrozen surface keeps no arrays of the old one, and no cycle of a solvation loop or geometry of a walk, a refused one's successor too, starts beside the forward pass and factors of the one before, nor a cycle beside older mean fields than the last, with the energies and forces unchanged | `test_walk_memory_release` |
| the state models' force of a Kohn-Sham reference carries the motion of its XC grid | `test_state_model_ks_force` |
| the mean-field part of the MP2, ADC(2) and state-model forces is the tiled assembly, the same bits at every rank count | `test_correlated_mean_field_force` |
| the stage pipeline's four named solvent schemes and scheme B: refusals, stamps, external S0 Hessian; forces against their own energy, the stages, their restart, the saddle check, each on the DF and the ISDF-K mean field | `test_photophysics_scheme_b`, `test_photophysics_scheme_b_forces`, `test_photophysics_scheme_b_forces_isdf`, `test_photophysics_scheme_b_forces_formaldehyde`, `test_photophysics_scheme_b_stages`, `test_photophysics_scheme_b_stages_isdf`, `test_photophysics_scheme_b_saddle` (slow), `test_photophysics_scheme_b_restart` (about 41 minutes, heavy); the loop's mean field over ranks and along one surface: `test_hf_state_ranks`; the loop's SCF accepted at the floor of its orbital gradient, flagged and counted in the stage record: `test_scf_grad_floor`; the run's one quasiparticle set over its surfaces: `test_qp_set_carried`; the walk recipe and members beyond the pole condition to the outside curve: `test_walk_recipe`; a loop that cycles stops before its cap, or goes on damped: `test_solvation_loop_stall`; a loop tied to the gradient stops only below its charge floor: `test_tied_loop_floor`; charges carried to the next geometry by cavity site: `test_solvation_carry_by_site`; a walk out of budget while still descending resumes: `test_walk_budget_descending`; a resumed scheme-B walk restores its surface from the record: `test_scheme_b_resume_restores_surface` (heavy); a long stage of a run says where it is: `test_progress_lines`; a switched pair at a tie joins one group: `test_qp_switched_pair_tie`; in mode B a tied Kohn-Sham-degenerate pair is solved as one group, invariant to its rotation: `test_qp_tied_pair_mode_b` (slow); a third orbital close to such a pair in the mean field joins its block at one energy, invariant to its rotation, with its force: `test_qp_tied_pair_third_orbital` (slow); tied pairs that share an orbital are one group: `test_qp_tied_pairs_share_orbital` (slow); joining two orbitals into a group leaves their switched couplings, and the energy, where they were: `test_qp_joined_pair_switch` (slow); a T1 walk from R0 (`--t1-start r0`): `test_t1_walk_from_r0`; a walk starts from the solvent charges its vertical kept: `test_walk_start_charges`; the saddle check of the ground-state minimum (`--s0-saddle-check`): `test_s0_saddle_check` (slow); the adiabatic S1, T1 and dE_ST in the t1 record: `test_adiabatic_energies_record`; every root's point-group irrep in the vert record: `test_vert_root_symmetry` |
| analytic gradients: the ISDF fit and its adjoint, the force's pieces in tiles, one SCF per record | `test_skeleton_tiles`, `test_xc_grid_response`, `test_xc_grid_threads`, `test_mean_field_force_tiles`, `test_fitted_mean_field_force`, `test_one_fit_adjoint`, `test_fit_adjoint_stability`, `test_one_fit_forces_follow_their_energy`, `test_sop_force_follows_its_energy`, `test_adjoint_grid_tiles`, `test_qp_set_by_rows`, `test_one_scf_per_record`, `test_row_fit_frozen_layout`, `test_ao_product_fit_adjoint`, `test_ao_product_fit_rows`, `test_ao_product_fit_live`, `test_isdf_test_sets`, `test_ao_product_isdf_k`, `test_isdf_rows_census`, `test_isdf_radii_search`, `test_exchange_skeleton_split`, `test_exchange_realization`, `test_fitted_exchange_conditioning` |
| several states off one evaluation: one forward pass, one Casida solve per spin | `test_shared_states` |
| couplings, spin-orbit and relaxation records read off one evaluation; a second forward at the reference is the first bit for bit; one sign convention for Casida vectors | `test_shared_evaluation_consumers`, `test_second_forward_bitwise`, `test_casida_phase` |
| a frozen surface along a walk: interpolation frames that turn with the molecule, the mean field's pair layout kept | `test_body_fixed_frames`, `test_scf_frozen_pair_layout`, `test_linear_frames` |
| the SCF record and its optional warm start and Newton finish; a converged mean field kept on disk so a relaunch starts from it; a relaxation's quasi-Newton Hessian | `test_scf_convergence`, `test_stored_warm_start`, `test_relax_hessian` |
| the SCF's DIIS on its scaled DIIS matrix: no averaging tail at tight thresholds, the displaced solvated geometry that stalled | `test_scaled_diis` |
| the metric factor of a density fit chosen from the metric's spectrum, the same on every BLAS, serially and over ranks | `test_metric_mode_by_spectrum` |
| the quasiparticle energy on the BSE diagonal: the pole model's frozen verdict, the scissors' static terms, the force against its own energy | `test_pole_model_route_frozen`, `test_inside_scissor_static_term`, `test_solvated_outside_scissor`, `test_qp_energy_assembly` (slow) |
| a pole model that keeps its quasiparticle: a fitted model with no root of pole strength `qp.sop_refit_z_min` frozen on the start poles at the reference for a lone orbital, flagged; a group's common poles are one fit of every element of its contraction from the log-spaced start, no worse conditioned than that start and the same in every basis of its orbitals, on which its Newton converges to one root per member, the same after one ulp of every input; acetaldehyde/cc-pVDZ PBE0, one occupied orbital's data and one group's | `test_sop_lost_quasiparticle` |
| a pole model whose diagonal residues are fitted >= 0 on each degenerate block's active poles: the HNO quasiparticles an unconstrained fit lost come back within 1e-4 Ha of explicit residues with no root of pole strength outside [0, 1], the map onto the active poles is the constrained fit and its transpose the adjoint, and a degenerate pair shares one support in every rotation | `test_sop_nonnegative_residues` |
| the space-time pass fits each degenerate block's pole model once, on the members' contractions summed, serially and over ranks: the partners of an NH3 e pair carry one set of poles and active sets | `test_sop_degenerate_block_rounds` |
| a surface keeps its pole sets wherever it is rebuilt: the frozen pole pattern (count, merged, poles on a bound) and active sets are recorded and kept by a rebuilt surface (a record without active sets keeps every pole), and a Hessian takes its reference at R0, keeps the pole counts of every cached force, keeps its reference when relaunched halfway and refuses a fresh one; water/cc-pVDZ HF, ISDF | `test_sop_pole_pattern` |
| the Laplace form of W at a real frequency refuses a grid whose time axis is its frequency axis (chi0 summed directly in frequency): the representation check and the screening both refuse | `test_laplace_refuses_frequency_axis` |
| the property set of the vertical stage and the walks' minima (--properties energies): no spin-orbit pass or coupling at R0 or at the s1 and t1 minima, the energies of the full set, the stamps, the stages that read couplings refused and the walks not | `test_vertical_properties` (slow) |
| R0 as the input geometry (--r0 input): the s0 stage records it with no SCF, the stamps say so and walked runs keep theirs, a later stage takes it unasked | `test_r0_from_input` |
| a vertical on the off-diagonal window (20 eV default) at the input geometry, TDA and full BSE: the record names the window, the cut and the orbitals left out | `test_b_vertical_at_input` |
| A full-basis run counts pyscf's own SCF cut once and every geometry of a walk keeps that count: the S1 energy smooth across an overlap eigenvalue crossing the cut (FD against the force), a strained count flagged, and on pyscf >= 2.13 the reference mean field pyscf's own | `test_span_count_held` |
| A followed state is matched across two geometries whose virtual counts differ, through the rectangular orbital overlap (the same match as in the full count), the change warned about and flagged; the warm start is carried the same way; an equal count is bitwise unchanged | `test_state_overlap_count_change` |
| A walk following its state by the anchor (`--track anchor`) follows the adiabatic root through a gradual mixing while it holds `ROOT_PAIR_OVERLAP_MIN` of the start state and refuses the jump up once it holds less (step-to-step following passes onto the other state silently); at an abrupt crossing, where no root continues the step, the anchor takes its root; a small anchor margin is warned about and flagged; the overlap mode logs what it logged | `test_root_following_anchor` |
| Inside the anchor's band a walk keeps the energy rank it entered on (planted 90-degree turns; the mutant without the hold alternates), a crossing passed out of the band is counted per round, and in a walk held in a point group the followed root keeps its irrep or the walk ends, the other spin's view on an irrep of its own; an S1 and a T1 walk of one launch held on different irreps | `test_root_following_band_rank`, `test_held_s1_t1_walks` |
| Where the start state is spread over a pair of roots, the root that plainly continues the last step stays in the anchor's band while it holds `ROOT_PAIR_OVERLAP_MIN` of the start state, so trials just past the band's edge stay on one adiabatic root (the mutant without the pair jumps to the other root at every trial); below that the anchor decides; a band is refused on its roots' joint weight of the start state, not one root's; each entry names the root's leading pairs and prints as the walk's tracking line | `test_root_following_pair` |
| An excited state below the ground state it stands on (Omega < 0, past an S1/S0 crossing): a single evaluation keeps its energy and is flagged, both walkers end a singlet walk at the first geometry below zero with the geometry and Omega recorded, a singlet walk that starts below zero does not start; a triplet walk below zero goes on to its minimum, flagged 'triplet_below_reference', with the lowest Omega and its geometry recorded | `test_reference_crossed` |
| A walk held in its start's point group (`--hold-point-group`): the group detected and its projector, a symmetric nudge, a planar start kept planar by both optimizers where the unheld walk breaks the symmetry; the policy stamped only when on and refused with the saddle check; S6 and S8 refused by name | `test_walk_held_point_group` |
| Scheme B's state models solve every SCF in the run's count of orbitals | `test_scheme_b_span_held` |
| the scheme-B vertical's properties in S0's equilibrium charges: where the singlet's equilibrium chain cannot be read there (ConventionsLost), the model is rebuilt there once and read on that chain, recorded as `props_chain` `rebuilt_in_s0_charges`, the event under `loop_refreezes` and flagged `vert_properties_refrozen`; unchanged without a loss, a second loss raised naming both, other exceptions passed on | `test_vert_properties_rebuilt` |
| a walk that did not relax whose end point its surface cannot read (`ConventionsLost`, `PivotsShort`): the stage stores that point with no properties, flagged `end_point_not_evaluated` with the refusal named, under scheme B and without; the rate table refuses the record; a T1 walk from it is flagged `start_from_unevaluated_end_point`; after a relaxed walk the refusal raises, other exceptions pass | `test_end_point_not_evaluated` |
| the vertical stage withholds R0's derivatives unless `policies.vert_derivatives` (no rate reads them): a GW-BSE vert record without them reads with every derivative field None, asking for one is refused naming the policy, a record of the old form reads as before; on ADC(2) the rate table is the same bits with and without the policy (`test_method_stages`) | `test_vert_derivatives_withheld` |
| a composed surface (`RPABSESurface`) answers a walk's questions about its followed state with its excited half's (quasiparticle switches and losses at a trial, the switches that stand where it was rebuilt, confirm, flags, the follow log); a refreeze keeps the state the walk followed, the refrozen excited half's root at the new geometry, also where its index moved | `test_composed_surface_walk_members` |
| E_HF of a Kohn-Sham density (`rpa_energy.reference_energy`) in a field in the core Hamiltonian and in point charges, unchanged in the gas phase and PCM | `test_reference_energy_fields` |
| scheme B on the dRPA ground state (`GWBSEState(ground='rpa')`): the relaxed density against the field derivative, the force in fixed charges and of G_eq against differences, the fixed point, no charges = the gas phase's `RPAGroundStateChain` / `RPABSESurface`, the refusals, the declared models of a run | `test_scheme_b_drpa_ground` (slow) |
| A default ISDF pivot count that runs short grows in a scheme-B loop cycle and at a walk's refreeze, flagged, and the grown count is carried to every later chain; an explicit count is refused; a rebuild keeps its declared runtime radii | `test_isdf_pivot_growth_loop` |
| Factors that miss an orbital density on a pivot count that can grow no further (whole parent, numerical rank, explicit count) are refused at the reference before anything was served and warned about, flagged 'isdf_orbitals_unrepresented' and carried on with after; a solvation loop's refreeze that raises it again ends flagged; the loop history's min eig(A-B) per cycle; the refusal's remedy per phase | `test_isdf_orbitals_unrepresented`, `test_solvation_loop_refreeze` |
| A mean field converged on another's distributed slices differentiates the fit those slices hold: its exchange skeleton's point chain is the pivoted selection's, not the unpivoted parent cloud, whether the selection is handed over or placed again | `test_shared_slices_point_chain` |
| The density-fitted factor B = V^-1/2 (P|pq) in the ISDF fit's gauge reproduces the fitted four-index integrals, and an adjoint on (eps, B) reaches the nuclei through the shared orbital-response Lagrangian and the three- and two-centre integrals (FD, water and formaldehyde, PBE0 on a DF mean field) | `test_df_factorization` |
| The density-fitted polarizability on the separable chain's time grid, proj(tau) and chi0 by the same transform, and its adjoint: the dRPA energy's force and a static-screening functional against FD; the ISDF chain's E_c on the same grid within its fit's floor of the density-fitted one | `test_df_space_time` |
| The quasiparticle-set pass reads its interaction through one factor interface: on the density-fitted factor eps^QP of the HOMO and LUMO (pole model and explicit residues) against FD, and the ISDF chain's roots on the same grids within its fit's floor of them | `test_df_quasiparticle` |
| chi0 summed directly in imaginary frequency on the density-fitted factor (the route's production mode, no time grid): the dRPA energy's and eps^QP's forces against FD, and the time grid's quadrature error beside it | `test_df_frequency_chi0` |
| BSE@GW on the density-fitted factor: the matrix-free roots the dense ones, `solve_bse_df`'s on its own gauge, and the forces of the lowest singlet (TDA and full), triplet and of an interstate element against FD, the static chi0 on the time grid and summed directly | `test_df_bse` |
| The excited-state surface on the density-fitted factor through the table's two density-fitted rows (chi0 summed in frequency, chi0 on the separable chain's time grid): the total gradient against FD of the same surface's energy, the identity naming the realization, a record read back bit for bit, the separable chain's Omega within its fit's error | `test_df_excited_state` |
| The dRPA ground state on the density-fitted factor (`DFRPAGroundStateChain`) and BSE@GW on it (`RPABSESurface` on one `DFFactorization`), through the table's density-fitted rows: E_0 and E_0 + Omega forces against FD, E_c against the dense density-fitted route in the same auxiliary basis and against the separable chain at G3, one B per mean field for both halves, a record read back, the fold refused | `test_df_drpa_ground` |
| The run's realization (`--realization isdf`, `df`, `df_tau`): each takes its surface and mean field under the walk recipe, the default leaves the declaration's identity and stamps as they were, a density-fitted store is refused to a separable run, a mix is refused, df_tau declares on the dRPA ground state and its analytic Hessian is refused | `test_realization_recipe` |
| A chain keeps its reference's count of orbitals at every geometry, from its own factory or a mean field handed in, where an SCF would cut another number of directions; an equal count is untouched | `test_chain_holds_orbital_count` |
| a GW-BSE derivative coupling over degenerate orbital pairs (within COUPLING_DEGENERACY_TOL): both terms hold the pairs' rotation, the configuration term moves them with A^sym and the interstate element's multiplier solve keeps their Lambda at zero, its Fock partial taking a group's Lambda on them; a coupling with a member of a degenerate pair of roots is flagged; on s-triazine the couplings against a Richardson difference (2e-4 between non-degenerate roots, a percent with a degenerate member) | `test_coupling_degenerate_pairs`, `test_coupling_degenerate_pairs_fd` (slow, about half an hour on a workstation) |
| A pair of roots closer than COUPLING_GAP_MIN in the vertical: its coupling is NaN and flagged, the record kept; asked for alone it is refused, and so is a rate on a derivative built on it | `test_coupling_gap_undefined` |
| The s0 stage relaxes the declared ground state: E_HF + E_c^dRPA under --ground rpa (the excited surfaces' E_0, its force against FD), E_KS of the mean field under the default; a stored s0 of the other ground state is refused; the hess stage on the same E_0 (numerical: the dRPA force's differences, its modes those of the dRPA minimum; analytic refused under rpa; an external file flagged 'hess_ground_mismatch') | `test_s0_declared_ground` |
| the photophysics ISDF-K mean field on its own declared fit (--scf-isdf-test-set, --scf-pivot-points): it reaches the handle and the stamp, the factors' fit does not, a handle on another fit is refused, the s0 walk runs on a tabulated and on a pivoted mean field (the reference's selection frozen), the vertical stands on it | `test_isdfk_scf_numerics` (slow) |
| the vertical stage on the analytic continuation (`--residues pade`): its energies beside the pole model's, no derivative in its record, every reverse pass, walk stage, scheme B, quasiparticle Hamiltonian and adaptive set refused, a per-element basis on a pivoted ISDF-K mean field | `test_vertical_continuation` (slow) |
| vibronic band shapes and radiative rates | `test_band_shape`, `test_photoluminescence` |
| bands with Duschinsky rotation and frequency change: the displaced-oscillator limit, a sum over states, the branch of the square root, the model from two Hessians | `test_duschinsky` |
| the Duschinsky guard: a rectilinear model with soft modes turned into stretches (DMABN S1/T1), a sum-rule lambda or a band first moment far from the energies, is refused and the rate chain falls back to displaced oscillators; a rigid pair passes | `test_duschinsky_guard` |
| the curvilinear Duschinsky matrix: the non-orthogonal band against a sum over states, water against the Wilson GF route, the Cartesian overlap at one geometry, a turned methyl kept on its torsion, DMABN S1/T1 soft modes kept out of the stretches | `test_curvilinear_duschinsky` |
| the out-of-plane motion of an atom without torsions (formaldehyde, BF3, ketene, ammonia): the displacement from planar, nearly planar and pyramidal references, an inversion, a pyramid that opens in closed form, the Duschinsky matrix there and back, ClF3 through 180 degrees, square-planar platinum domed, twisted and with a side-on ligand | `test_curvilinear_planar_centre` |
| the classical soft-mode block of the Duschinsky bath: a frequency-unchanged soft mode is its quantum band at 300 K, no soft mode is bitwise the quantum bath, DMABN RISC passes the guard at 300 K | `test_duschinsky_soft_modes` |
| the band cumulants of a wide Duschinsky band read the closed-form mean (DMABN rectilinear and curvilinear), a narrow band keeps its first-step bits, a band that never settles is refused | `test_duschinsky_cumulants` |
| the ablation ladder records a rung whose switches make no rate model (the MLJ rung of a gas ladder with a Gaussian width, and the rungs on it) as refused and goes on | `test_rate_ladder_refusals` |
| the Herzberg-Teller band of a curvilinear (non-orthogonal) Duschinsky model against a sum over states, its independence of the expansion point, the rectilinear band at an orthogonal J | `test_herzberg_teller_curvilinear` |
| the ISC/RISC rate chain of any method's minima: every ablation switch moves the rate as its physics says; the Condon, single-T1 and Marcus-Levich-Jortner limits bitwise; one mode set is the displaced oscillator; the gradient route is the displacement route on a harmonic surface; another method's minima through the same protocol; the diabatic two-state mixing of a near-degenerate path: its exact thermal weight against quadrature, the perturbative rate in the weak limit to O(r^2), the switch at the stated ratio, saturation as the gap closes, a manifold that moves coupling and creates none | `test_rate_chain` (about a minute) |
| conformers beyond the torsional grid: ring puckering (Cremer-Pople), pyramidal inversion, mirror degeneracy and free-energy weights, the restrained torsion scan and its barrier, a sweep that halves its increment where the followed state is lost or a point does not converge, the twisted-triplet pairing | `test_conformer_space` (about 4 minutes) |
| Herzberg-Teller intensity: off = Condon, a forbidden transition's false origin, a sum over states with Condon/Herzberg-Teller interference, the dipole derivative, the radiative rate over the band | `test_herzberg_teller` |
| Herzberg-Teller dmu/dq of a BSE@GW state: phase tracking by the transported overlap, a rotated degenerate pair matched as a subspace, a solve without the roots refused, formaldehyde S1 stable under sign flips and step | `test_herzberg_teller_bse` |
| Förster annihilation and transfer: dipoles between two excited states against a full-CI transition density (singlets and triplets), the overlap of many lines of one band by one lattice convolution against the direct sum, C6 against Gaussian bands, the golden-rule radius against the spectroscopic Förster equation and its textbook constant | `test_forster` (about 5 minutes) |
| atomic polar and axial tensors: the dipole's central difference, the orbital overlaps in a magnetic field, the solve at a frequency against the sum over every BSE root, a state's fitted excitation energy against that sum on a closed shell and a radical, unchanged strengths under a translation, the restored relation of position and velocity on a site model; the direct-RPA energy's polar tensor; an unrestricted closed shell against the restricted one, a radical's tensors against differences | `test_vcd` |
| the mean fields the vibrational tensors follow whole: interpolated exchange without an analytic derivative, an unrestricted density-fitted functional (the refused ones are in `test_vcd`) | `test_vcd_mean_fields` |
| the curvature of the direct-RPA action between a real and a magnetic direction, on a site model: a uniform vector potential gives the dipole derivative, no dependence on the orbital frame | `test_rpa_berry_curvature` |
| the same curvature on the ground-state chains: the pair state against dense matrices on random factors, the density-fitted chain against the four-index one for every nucleus on Hartree-Fock and hybrid orbitals, reciprocity of two fields and the translation relation on PBE0, the separable chain against the density-fitted one | `test_rpa_magnetic_curvature` |
| force constants by differencing the analytic gradient | `test_numerical_hessian`, `test_mode_hessian`, `test_hessian_frozen_pair_layout` |
| the analytic Hessian on three-index integrals: the dRPA ground state and the followed BSE root, against differences of the force and against the dense route | `test_df_drpa_hessian`, `test_df_bse_hessian` |
| the same Hessian on the separable factors and on an ISDF-K mean field, against differences of the force | `test_isdf_hessian` |
| the analytic Hessian of a state equilibrated in a continuum, its curvature with the slow charges held, and its dipole derivatives, against differences of the loop's force and of the relaxed dipole | `test_solvated_hessian` |
| the analytic Hessians with their coordinates divided over ranks, in the gas phase and in a continuum: one result on every rank, equal to the serial one | `test_hessian_over_ranks` |
| `surface_hessian(route='analytic')` against central differences, what refuses it, and the photophysics stages hess, hess_s1 and hess_t1 on it | `test_analytic_hessian_route` |
| the softest modes and the hybrid Hessian from products of an analytic Hessian with a few directions | `test_low_modes` |
| fragment-diabatic BSE (Tamm-Dancoff and full) and its analytic gradient | `test_fragment_diabatic` (about an hour) |
| the fragment-diabatic BSE with the quasiparticle Hamiltonian (A_sw, mode B): A_eff does not depend on how a degenerate switched pair's orbitals rotate into each other (the pair taken at its mean root by the Kohn-Sham pair rule), the same pair solved diagonally is refused, the root gradient through the partition is the chain's, the element gradients match finite differences (Tamm-Dancoff and full) | `test_fragment_diabatic_qp_hamiltonian` (about 14 minutes) |
| the off-diagonal quasiparticle window (`qp.offdiagonal`): the elements and their adjoint on model data (a group's resolvent through a degenerate pair); in the chain the window frozen with the set, its orbitals past the set at their scissored energies on poles fitted to their own contractions (recorded, with their nearest poles), the groups left as solved, the force against its energy (Hartree-Fock, PBE0, groups, toluene, past the set with tier and curve scissors), dense against matrix-free, sliced over ranks; water and formaldehyde aug-cc-pVDZ, LRC-wPBEh, Tamm-Dancoff, the window at the set's edge, the default 20 eV window and the full 2 Ha window, gas and toluene | `test_qp_window`, `test_qp_offdiagonal_window`, `test_qp_offdiagonal_window_fd` (heavy) |
| mode B of the off-diagonal elements (`qp.offdiagonal_at` 'mu'): each element Re Sigma^c_pq at the mean field's mid-gap on the units' own poles, the diagonal and the groups as mode A; the force against its energy for the window and the switched pairs (Hartree-Fock, PBE0), the refusal without elements, the identity at the default; water and formaldehyde aug-cc-pVDZ, LRC-wPBEh, Tamm-Dancoff, the 20 eV window and A_sw, singlet and triplet | `test_qp_offdiagonal_mode_b`, `test_qp_offdiagonal_mode_b_fd` (heavy) |
| the Kohn-Sham pair rule of mode B (`qp.ks_block`): a pair closer than Delta2 in the mean field at the mean of its roots, Z-renormalized and blended by its Kohn-Sham gap; the pair's and a chain's (three orbitals, two links, one cluster) adjoint against finite differences on synthetic pole models, the chain switching on smoothly, the diagonal scheme's flag; the force with the rule widened onto water and formaldehyde aug-cc-pVDZ, LRC-wPBEh, Tamm-Dancoff, the 20 eV window and A_sw, at two steps; the rule off in mode A and without elements, a record without it resuming without it; the pole gate (a pair whose mean root sits on a pole of its self-energy falls back to its mode B elements, smoothly): its ramps' and an indefinite pair's adjoint on synthetic models, and C3H2 aug-cc-pVDZ BHandHLYP at its triplet-minimum geometry, where such a pair is indefinite, evaluated and its force against central differences | `test_qp_ks_block`, `test_qp_ks_block_near_pole` (slow), `test_qp_ks_block_fd` (heavy) |
| a cluster of the Kohn-Sham pair rule (`qp_ks_block.KSCluster`, three orbitals chained by their pairs, taken as one block at one energy): its levels against a rotation of its orbitals into each other on a common pole operator (where the pairwise rule's move), its adjoint against finite differences on synthetic pole models (a triangle at full and ramped weight, with and without the switch's s), a link switching off without a step in H or its slope, a lone pair forming no cluster; the quasi-boson Hessian tangent's M^-1/2 on jets against central differences; the switch's blended energies of a Kohn-Sham near-degenerate set (one energy for a degenerate pair, the adjoint against differences) | `test_qp_ks_cluster` |
| the dense quasi-boson 'df' rows: E_0's row reads the auxiliary basis exactly as the excited and the charged rows do, the ground surface a driver builds fits in the excited surface's basis, and an adiabatic driver refuses a mean field the ground force would refuse before any walk | `test_dense_df_ground_row` |
| the switched pair coupling (`qp.switch`): the switch and a group's derivative of it; far apart the groups alone, bitwise; the force against its energy inside the switching region (Hartree-Fock and PBE0 in the gas phase, Hartree-Fock in toluene); a mixed pair lost apart and matched inside a switched chain; two inside-scissor members sharing their shifts by s, and the force with them chained; the refusals | `test_qp_switch` |
| a followed quasiparticle branch gone with no quasiparticle left (a negative-weight pole annihilated it, thiophosgene BHLYP S3 data): flagged `qp_branch_lost_to_curve`, a walk refuses the trial and refreezes at its last accepted geometry with the orbital outside the set, one way; a frontier orbital or a set that is no admitted one keeps it, flagged | `test_qp_branch_lost_to_curve` |
| the root of a core level is searched about its bare level too, and evGW goes on where a level has no root: the windows, the 1s and 2s levels of Cl in HCl with PBE against the poles of their self-energies, evGW on them and on planted steps | `test_qp_core_windows` |
| a level without a quasiparticle keeps the strongest root of all scan windows: equations made from chosen roots and weights, a virtual level of water, one aluminium level at two equivalent k-points | `test_qp_root_all_windows` |
| a followed branch that goes on on a satellite (its root and the root of largest weight at or below QP_WINDOW_Z_MIN, acetylene Delta_u slot 14): logged lost and stranded, flagged `qp_branch_lost_to_curve`, the walk refreezes with the orbital outside; kept and flagged `qp_branch_flipped` on a set that is no admitted one or a frontier orbital; planted branches | `test_qp_followed_satellite_lost` |
| a quasiparticle-Hamiltonian group that fails (Newton short of self-consistency, or an eigenvalue across the gap): where its seed is frozen its members leave the explicit set, recorded with the reason, flagged `qp_group_unconverged_demoted`, and the set left is solved; at a walk's trial geometry they are lost and the walk refreezes; a group holding the HOMO or the LUMO, or one of a set that is no admitted one, keeps its solve, flagged `qp_group_failed_kept`; planted groups | `test_qp_group_failure_demoted` |
| a frozen group that mixed on a walk with an orbital the reference cut sends out: the refusal names the slots that mixed beside their partners, `absorb` keeps them, and where the cut takes a partner its edge leaves with it, one way, flagged `qp_absorbed_link_left`, the LUMO never; a refreeze that rebuilds the units that refused ends the walk, flagged `convention_refreeze_reproduced_refusal` (Cartesian and geomeTRIC walkers, and on the composed `--ground rpa` surface) | `test_absorbed_link_cut` |
| an explicit orbital at the edge of a set with no quasiparticle-Hamiltonian group that rotates into an orbital outside the set: the refusal keeps the edge link, `convention_refreeze` rebuilds on it once, and the edge leaves with its partner (aniline_sapp S1) | `test_conventions_edge_to_outside` |
| a refreeze loop keeps the outside curve's structure from its second pass (`curve_layout_carried`, `OutsideCurve.structure`): a toy surface whose rebuild re-decides its convention oscillates through REFREEZE_MAX_PASSES without it and converges at pass 2 with it; a probe crossing a bin edge moves the curve by the jump of a median, a carried structure by the probes alone, a dropped probe keeps its verdict; a structure that no longer holds (a probe of a knot now a satellite or no quasiparticle, a changed probe set, a probe matched below CONVENTION_SPAN_MIN over the walk) is decided afresh at that pass and flagged `outside_curve_layout_redecided`; a water/cc-pVDZ chain refrozen at a displaced geometry records the pass that decided each curve | `test_refreeze_curve_layout` |
| a refreeze loop held to three passes on the walk gate's formaldehyde/cc-pVDZ production surface, killed between passes 2 and 3 and resumed from the state on disk: the rebuild carries the same curve structure (decided at pass 1) and lands on the uninterrupted loop's minimum, energy and drift to the bit | `test_refreeze_curve_resume` |
| a convention refreeze whose absorption the rebuilt reference undoes: an edge that mixed with an orbital whose followed branch a walk lost leaves the explicit set with it, one way, flagged `qp_absorbed_link_left`, so the rebuilt units are not the ones that refused; a tie of a switched pair is judged by whether the rebuild holds the pair in one group, not by the units, which a switched chain keeps | `test_refreeze_partner_left` |
| the length of a walk's next step after a refused one: where the refusal names only an edge of the explicit set and an orbital outside, on a surface frozen at the last accepted geometry, nothing is rebuilt and the step is shortened at once; a rebuild that moves the energy keeps the count of refusals, so the second one shortens the step, also in a walk resumed between the two (Cartesian and geomeTRIC walkers) | `test_walk_refused_steps` |
| a walk stopped after any accepted step and resumed from its checkpoint evaluates the geometries of the whole walk, bit for bit (Cartesian and geomeTRIC, with and without a starting Hessian, after a rebuild, on two ranks); points of another walk, or ones geomeTRIC does not ask for again, are not used; after a refused step geomeTRIC starts on the Hessian it had | `test_walk_resumed_steps` |
| the drivers on a method's state models (`method_stages`, `solvated`) hand the stored walk to the optimizer: a walk stopped after an accepted step evaluates the geometries the whole walk evaluates (Hartree-Fock water in toluene, both engines; an ADC(2) triplet, which keeps its root); an older geomeTRIC state, without the points of its run, is read; a walk stays in the engine it was walked in | `test_walk_drivers_resume` |
| the rebuild such a walk leaves out, made: a solvated GW-BSE surface of water built again where it was frozen matches the orbitals in the same units and gives the same energy, and after an accepted step it is rebuilt as before | `test_solvated_rebuild_repeats` |
| two explicit quasiparticles that mix with each other in the diagonal scheme (no quasiparticle Hamiltonian): the refusal names the pair and the remedy, the quasiparticle Hamiltonian, which makes such a pair one group; a rebuild reads the set's membership through one span, so it does not refuse there | `test_diagonal_swap` |
| a quasiparticle switch a rebuilt surface makes in its own evaluation at the geometry it was rebuilt at stands where every new root is a quasiparticle, recorded as `qp_switches_at_refreeze` and flagged `qp_root_switched_at_refreeze` (Cartesian and geomeTRIC walkers); a new root that is no quasiparticle and an ordinary trial are refused as before; a branch lost there, also after a switch pinned at the trial whose root is no quasiparticle at the accepted geometry, chains into the branch-lost refreeze inside the same event (`qp_lost_at_refreeze`, flagged `qp_branch_lost_at_refreeze`); `qp_switches_at` read through the chain, the state model and the solvated surface | `test_walk_switch_at_refreeze` |
| a chain rebuilt from its record (a resumed walk, a restarted stage) solves an admitted set as the chain it was: the record keeps `qp_low_weight_outside`, an older record takes it from the surface it replaces or the declaration, and the chain and each twin demote a planted failed group, weak group and lost lone root alike | `test_chain_record_admitted` |
| two inside-scissor members of the switched coupling crossing as one block (`qp.switch`, `_blend_elements`): PBE0 formaldehyde across the avoided crossing of virtuals 12/13, their static element s <p|Sigma_x - v_xc|q>, the energy smooth across it and the force its central difference there | `test_qp_blend_pair_unit` |
| fragment-diabatic ADC(2) (singlets and triplets) and its analytic gradient | `test_fragment_adc2` |
| analytic ADC(2) derivative couplings between excited states: dense and tiled routes, the diagonal limit is the excitation gradient, central differences of the ISR eigenvectors in the symmetric gauge | `test_adc2_derivative_coupling` |
| the ADC(2) second-order spin-vibronic derivative: the spin-orbit mean-field adjoint, the amplitude adjoint of the ISR transition density, the remainder D against central differences at fixed ISR vectors, the rate layer's ADC(2) minimum carrying it | `test_adc2_spin_vibronic` |
| the complete ADC(2) spin-orbit derivative (the response of both eigenvectors plus D): central differences of the element itself for S1-T1 and S1-T2, tiles, two ranks, a near-degenerate root | `test_adc2_soc_complete` |
| the ADC(2) ground-to-excited derivative coupling d(S0, S1) (`gradients.ground_coupling`, the ADC(2) seed): the finite difference of the truncated determinant overlap of the exact ISR on the density-fitted Hamiltonian, frozen core against the linearized overlap, dense and tiled routes, two ranks, refusals, k_ic through the rate table | `test_adc2_ground_coupling` |
| internal conversion with the two orderings of a non-Hermitian coupling (`rates.internal_conversion_rate` d_reverse): Hermitian bitwise, the product -F_0n F_n0, a negative product flagged | `test_ic_reverse_coupling` |
| ADC(2) out of solvent equilibrium: the force of G_neq(X | S0) for S1 and T1 in toluene against central differences, the MP2 ground state's loop response by lambda differences (`MP2State.loop_response`) | `test_adc2_noneq` (slow) |
| the TADF stages on a method plug-in (`photophysics.method_stages`, ADC(2)): the run and its table, a relaunch that computes nothing, another declaration refused, an unconverged walk set aside, refusals | `test_method_stages` (formaldehyde 6-31G walks, minutes) |
| the fragment population callback answers pyscf's full-tensor and `mode='pop'` (2.14) calls with the same localization cost | `test_population_tensor_pyscf_modes` |
| the fragment partition of the periodic BSE: one k-point is the molecule, a 3-point mesh is the supercell, the blocks are complete | `test_kpoint_partition` |
| the same over ranks: mean fields apart by rounding and phases give rank 0's pairs, matrix and diabats | `test_kpoint_partition_ranks` |
| the fold of the pairs into the diabats as a function of energy: a level on a half-infinite chain, sum rules, the static fold below all pairs, the dense resolvent of real, complex and full-BSE matrices, no dependence on the window | `test_spectral_fold` |
| molecular excitations on a metal as diabats: the coupling of a tight-binding model against the hopping into empty and out of filled levels, the norm that the Pauli principle leaves, phases and equal levels, a molecule written in several images, levels that differ between k and -k, the diabats of a gap far away, hopping and energy transfer with the distance | `test_metal_diabats` |
| the fragment partition's checkpoint over ranks: rank 0 reads, every rank gets its verdict and arrays bit for bit | `test_fragment_checkpoint_ranks` (thread-ranks under pytest; `mpirun -n 2` as a script) |
| the triplet fragment partition (GW-BSE and ADC(2)) and the triplet-triplet (Dexter) coupling with its gradient | `test_fragment_triplet_transfer` |
| triplet-triplet annihilation: the triplet-pair configuration model against full CI; golden-rule transfer rates between molecules | `test_tta_coupling`, `test_transfer_rates` |
| an environment from a charged structure file, and the diabatic gradient in it | `test_protein_environment` (unit tests in seconds; the gradient gate about 10 minutes) |
| the QM/MM boundary: link atoms at a ratio of the cut bond, the lever rule, ORCA's point-charge and force-field files; the fragment-diabatic elements through a link atom against finite differences | `test_qmmm_boundary`, `test_fragment_diabatic_link_atoms` (heavy) |
| distributed linear algebra; a dense eigensolve past the 32-bit LAPACK workspace (naux > 32766) | `test_numroc`, `test_elpa_casida`, `test_elpa_eigh_mpi`, `test_eigenvector_gauge`, `test_lapack_safe_eigh`, `test_lapack_safe_eigh_past_the_boundary` (n = 32768, heavy tier) |
| MPI: the context, `lockstep` and the collectives | `test_mpi_context`, `test_mpi_grid_primitives`, `test_mpi_map`, `test_layering`, `test_ordered_reductions` |
| MPI: the GW/ISDF kernels over ranks | `test_correlation_fit_over_ranks`, `test_density_residual_solve`, `test_kernel_lockstep`, `test_simulated_ranks`, `test_half_tile_pairs`, `test_static_sweeps`, `test_isdf_fit_ranks`, `test_dyson_over_frequencies`, `test_frequency_rows_serial_shaped`, `test_qp_states_over_ranks`, `test_sliced_factors`, `test_gw_tiles_distributed`, `test_frequency_rounds`, `test_sop_fits_over_ranks`, `test_factor_storage_protocol` |
| MPI: the BSE Davidson over ranks | `test_block_action_split`, `test_isdf_block_action_rows`, `test_block_action_trims`, `test_davidson_lockstep`, `test_distributed_trial_space`, `test_screened_kernel_shared` |
| MPI: the distributed SCF | `test_distributed_df`, `test_distributed_diis`, `test_static_exchange_distributed`, `test_chain_distributed_scf`, `test_point_charges_over_ranks`, `test_point_charges_mpi` (real MPI), `test_distributed_scf_grid`, `test_grid_cut_by_cost` (the ranks' grid points at equal estimated cost), `test_orbital_response_distributed`, `test_state_pair_force_distributed_ks` |
| MPI: a solvated chain on the row fit and sliced factors, the solvated SCF over ranks | `test_solvated_row_fit`, `test_solvated_sliced_energy`, `test_solvated_scf_ranks`, `test_adaptive_solvated_ranks`, `test_tadf_rank_paths` |
| MPI: surfaces and the optimizer over ranks | `test_surface_comm`, `test_optimize_under_ranks` |
| periodic: GDF integrals, response, W, BSE, self-energy | `test_pbc_df_integrals`, `test_pbc_casida`, `test_pbc_w`, `test_pbc_bse`, `test_pbc_amplitudes`, `test_pbc_self_energy`, `test_pbc_sigma_folding`, `test_pbc_rpa`, `test_pbc_kpath`, `test_pbc_gdf_build` (factors from one open file, and built over ranks), `test_pbc_symmetry` (k-mesh point group) |
| periodic: self-consistent GW, its static vertex and the head of W; its fixed point against the molecular scGW and a supercell | `test_pbc_scgw`, `test_pbc_scgw_vertex_tau`, `test_pbc_scgw_outside` |
| periodic: the q -> 0 head from the transfers of a mesh, by lattice sums | `test_pbc_head_limit` |
| periodic: one-shot GWGammaInf on its linearized density matrix | `test_pbc_dlin*`, `test_pbc_head`, `test_pbc_riccati`, `test_pbc_exchange_grid` |
| periodic: ISDF / THC | `test_pbc_isdf_gamma`, `test_pbc_isdf_kpts`, `test_pbc_isdf_kindex`, `test_pbc_isdf_symm`, `test_pbc_isdf_rpa`, `test_pbc_isdf_gw`, `test_pbc_isdf_2d`, `test_thc_rank_grids`, `test_thc_metallic_frequency_grid` |
| periodic: the Fermi level of the quasiparticles of a metal | `test_pbc_quasiparticle_mu` |
| periodic: a mean field with fewer orbitals than basis functions, in every one-shot route | `test_pbc_placeholder_levels` |
| periodic: the quasiparticle Hamiltonian and the self-energy between bands | `test_pbc_qp_hamiltonian` |
| periodic: exchange, levels and missing q -> 0 term of one-shot G0W0 | `test_pbc_g0w0_conventions` |
| periodic: the q -> 0 head of W in one-shot G0W0 and in the BSE | `test_pbc_head_one_shot` |
| periodic: the BSE at q = 0 without a matrix, for gaps and partly filled levels, against the matrix | `test_pbc_bse_action` |
| periodic: metals | `test_pbc_occupations`, `test_pbc_fractional_bse` (the BSE with partly filled levels against the linearized equation of motion of the density matrix, and its vertex self-energy), `test_metallic_grid_wiring` |
| periodic: slabs | `test_pbc_rpa_damping`, `test_pbc_low_dim_support_wiring`, `test_pbc_slab_limit`, `test_pbc_slab_head`, `test_pbc_2d_head`, `test_pbc_lattice_head`, `test_pbc_smallq`, `test_pbc_solvent_screening` |

The periodic tests run the same way (`python tests/test_pbc_isdf_gw.py`); the
pytest-style ones hand themselves to `pytest.main` and return its exit code.
`test_pbc_isdf_kindex`, `test_pbc_kpath`, `test_pbc_2d_head`,
`test_thc_metallic_frequency_grid`, `test_pbc_df_integrals`, `test_pbc_casida`
and `test_pbc_w` take seconds; the metal and slab tests take minutes.

A file ending in `_quick` is the fast twin of the slow file it names in its
docstring: the same claim at the same bar, on fewer cases. The
force-follows-energy twins take one difference along a seeded direction over
every coordinate (`directional_difference.py`) instead of one per component.
The slow file still runs nightly and keeps every case.

## The ISDF and BSE tests, in the order they build on each other

These are worth reading as a sequence, because each one guards a property
the next one assumes:

- `test_isdf_jk_memory_independent` and `test_isdf_jk_gradient_guard` — the
  J/K builder. The free memory of the machine never picks the arithmetic, and a
  gradient that would ignore the ISDF fit is refused and points to the force
  that exists.
- `test_frame_sign_convention` — the interpolation grid is placed in per-atom
  frames whose axis SIGNS are pure gauge: negating one permutes grid rows and
  moves no point. Deterministic, continuous through planar geometries, and the
  energy invariant under every sign pattern.
- `test_grid_radii_optimizer` — the radii themselves, against Duchemin & Blase's
  published tables. The objective is multi-modal, so a single descent is
  unreliable; this checks that multi-start fixes it, that `n_start=1` gives a
  single descent, and that recipes coexist in the shipped table.

`test_bse_screening_energies` guards the other half of the same question: not
which basis W is expressed in, but which energies it is screened at. The BSE
diagonal carries the quasiparticle energies while W is screened at the
mean-field ones, and a 4-center solver has to be told that with `eps_screen=`
because it rebuilds the direct term itself. Getting it wrong is worth more than
the auxiliary basis error it looks like, and does not shrink under refinement.

`test_davidson_isdf_bse` is the gauge test of the pair: the matrix-free BSE
action against the dense Casida solver, plus the negative control of pairing
ISDF factors with a cderi-gauge `W_aux`, which stays self-consistent and gives
the wrong spectrum.

## The two tests that assert a failure, and why

Both guard properties that nothing else in the suite would notice going away.

`test_evgw` drives the loop by hand with the quasiparticle equation anchored on
the iterate instead of the mean field, and asserts that it diverges — the gap
opening by more than an eV every cycle. That version still runs and still
prints plausible numbers, so without the assertion, dropping `eps_anchor` would
leave every other check in the file passing.

`test_casida_normalization` hands `oscillator_strengths` a raw pySCF vector and
asserts it is refused by name. pySCF normalizes to ⟨X|X⟩ − ⟨Y|Y⟩ = 1/2 where
this repo uses 1, the difference cancels out of every excitation energy, and
the consumer is quadratic in the vector — so the mistake is a silent factor of
two in every oscillator strength with every root at the right energy.

## The environment seam

`test_environment` pins the rule the three solvent tests rest on: an
environment enters in two places and only one of them is a choice. Whether it
dresses the interaction is asked in exactly one place (`dresses_interaction`),
and the Eq. (18) quasiparticle shift follows from that answer rather than from
a switch of its own. The negative control is `PointCharges`, which does not
respond, therefore screens nothing, and must move the quasiparticle energy
through the mean field alone.

`test_reaction_field` then checks the economy that makes the shift affordable:
ΔW needs one χ₀, the bare screening following from the dressed one by a
congruence in the auxiliary gauge, and the compact contraction that never
builds ΔW must equal the explicit form that does.

## Reference data

`adc_refactor_pins.json` holds pinned numbers several tests compare against. Regenerating a pin is a deliberate act: it changes what
the suite considers correct, so the reason belongs in the commit that does it.

Optimized ISDF grid radii ship in `src/Base/factorization/data/optimized_radii.json`. The
per-machine scratch cache beside it (`src/Base/factorization/data/radii_cache/`) is
gitignored, because the radii optimizer is a numerically differentiated descent
under threaded BLAS and does not reproduce across thread counts — the shipped
table is what makes a clean clone reproduce the suite.

## The multi-rank tests

The MPI rows of the table above are pytest files that also run as scripts
(`python tests/test_kernel_lockstep.py`). They run every rank as a thread of
one process (`simulated_comm.run_simulated`), with the real collectives moving real
bytes, because MPI cannot initialize inside a sandboxed test runner; they gate
the algebra of every split, not the wire. Several compare against a reference
version of the code, extracted with `git archive` from a pinned commit and
run in its own process, so they need the repository's history.

`test_mpi_routes` is the wire check: every distributed route against its
serial reference, inside one `with distributed(comm):`, under real ranks:

```bash
OMP_NUM_THREADS=1 mpirun -n 3 python tests/test_mpi_routes.py
```

Every rank's verdicts are gathered at the end and the script exits non-zero
if any check failed on any rank. Run serially it prints the serial references
and checks the one-rank paths; `run_simulated(main, n)` from
`tests/test_mpi_routes.py` runs the same checks over thread-ranks.

`test_solvated_scf_mpi` is the same kind of script for a solvent continuum:
the solvated mean field on DF and ISDF-K (with and without the Newton
finish) and the production S1 force in PCM, replicated and on the row fit
with sliced factors, against the serial references:

```bash
OMP_NUM_THREADS=1 mpirun -n 2 python tests/test_solvated_scf_mpi.py
OMP_NUM_THREADS=1 mpirun -n 3 python tests/test_solvated_scf_mpi.py
```

`test_correlation_fit_mpi` checks that the correlation fit is rank 0's on
every rank, row count and bits, also where the ranks' own spectra would split
at the eigen-replacement's cut, and that the MP2 ground state in a continuum,
tiled over the ranks, returns rank 0's numbers on every rank:

```bash
OMP_NUM_THREADS=1 mpirun -n 2 python tests/test_correlation_fit_mpi.py
OMP_NUM_THREADS=1 mpirun -n 4 python tests/test_correlation_fit_mpi.py
```

`test_density_residual_solve_mpi` checks that the orbital-density check's RI
fit is solved on one rank, that every rank returns the one-process residuals
bit for bit, and that a working set above max_memory is refused on every rank:

```bash
OMP_NUM_THREADS=1 mpirun -n 2 python tests/test_density_residual_solve_mpi.py
OMP_NUM_THREADS=1 mpirun -n 3 python tests/test_density_residual_solve_mpi.py
```

`test_exchange_skeleton_mpi` checks the four-centre exchange skeleton with
its atoms split over the ranks against two separate pyscf passes:

```bash
OMP_NUM_THREADS=1 mpirun -n 3 python tests/test_exchange_skeleton_mpi.py
```

`test_df_factor_build_mpi` checks that the DF factors of the tiled MP2 force and
of the folded ADC(2) operator are the same bytes on every rank:

```bash
OMP_NUM_THREADS=1 mpirun -n 2 python tests/test_df_factor_build_mpi.py
```

`test_explicit_residues_mpi` solves an explicit quasiparticle set with C_ov
held by pair columns over the ranks and checks every rank's roots and
adjoints against one rank's:

```bash
OMP_NUM_THREADS=1 mpirun -n 3 python tests/test_explicit_residues_mpi.py
```

`test_node_shared_mpi` builds node-shared arrays more often than an MPI
process has communicator contexts, and checks that the node communicator is
split once and that a window is freed only when no rank of the node still
holds its array. Run it on at least two nodes with several ranks per node:

```bash
OMP_NUM_THREADS=1 srun --mpi=pmi2 -N 2 --ntasks-per-node=4 python tests/test_node_shared_mpi.py
```

`test_gw_tiles_mpi` runs the quasiparticle solve's grid-tile sweeps on the
wire: W(0) and the self-energy's branch sums from sliced factors are the
one-rank results bit for bit, the window on slices is the replicated one, and
each rank holds its share of the tiles. Run it across nodes:

```bash
OMP_NUM_THREADS=1 srun --mpi=pmi2 -N 2 --ntasks-per-node=2 python tests/test_gw_tiles_mpi.py
```

`test_davidson_warm_start_mpi` checks the warm-started Davidson the same way:

```bash
OMP_NUM_THREADS=1 mpirun -n 2 python tests/test_davidson_warm_start_mpi.py
OMP_NUM_THREADS=1 mpirun -n 3 python tests/test_davidson_warm_start_mpi.py
```

`test_spin_orbit_mpi` checks that the two-electron spin-orbit mean-field term
is built on rank 0 alone and is rank 0's, bit for bit, on every rank:

```bash
OMP_NUM_THREADS=1 mpirun -n 2 python tests/test_spin_orbit_mpi.py
```

`test_elpa_casida` is another script meant for several MPI ranks:

```bash
mpirun -n 4 python tests/test_elpa_casida.py
```

It solves the three Casida branches and ADC's dense matrix once with every rank
taking part and once with the workers parked in `serve_distributed_solves`, and
compares each with the serial solve. On more than one rank a cell that fell back
to `eigh` fails, so a missing `pyelpa` shows as a failure, not as a pass. Run
serially, as the suite does, it checks the comparisons only.

`test_elpa_eigh_mpi` (`mpirun -n 4 python tests/test_elpa_eigh_mpi.py`) checks
the eigensolves a distributed run shares through ELPA -- the auxiliary metric's
eigen-replacement and root and the SCF's generalized eigenproblem -- against the
serial ones; without `pyelpa` it prints SKIPPED.
