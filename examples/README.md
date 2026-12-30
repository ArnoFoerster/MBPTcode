# Examples

Each file is self-contained and runnable: `python examples/01_adc3.py`.
Most use H2O/cc-pVDZ, so the numbers are directly comparable. The others:
`05` is cc-pVQZ, `06` the OH radical in STO-3G, `11` cc-pVTZ, `17`, `19` and `24`
aug-cc-pVDZ; `14`, `15`, `17`, `20`, `24` and `27` to `29` are formaldehyde, `31` is
hydrogen peroxide, `33` two ethylene molecules, and `18` is a periodic H2 slab. `34` is
diamond, `35` aluminium, `36` a layer of hydrogen atoms and `37` a chain of H2 molecules.

| file | what it shows |
|---|---|
| `01_adc3.py` | standard ADC(3), spin-free, matrix-free — the default route |
| `02_adc3_df.py` | the same with density fitting, for large bases |
| `03_en_adc3.py` | EN-ADC(3), spin-adapted — the production EN variant |
| `04_gw.py` | G0W0 and evGW quasiparticle energies on the default route |
| `05_vertex_gw.py` | vertex-corrected quasiparticle energies on a BSE-screened polarizability, against pyscf's EOM-IP-CCSD (cc-pVQZ) |
| `06_open_shell.py` | UHF / spin-orbital ADC(3) |
| `07_several_states.py` | several ionization states with pole strengths |
| `08_en_adc3_screened_singles.py` | EN-ADC(3) singles shift, bare vs RPA-screened (BSE-kernel channel split) |
| `09_isdf_gw_space_time.py` | cubic-scaling GW: an ISDF SCF, then the space-time self-energy on its factors |
| `10_gw_routes.py` | the four routes to one G0W0 energy: Casida (full ERIs / DF), imaginary frequency, space-time |
| `11_bse_davidson_vs_dense.py` | BSE two ways (Davidson, dense) on three integral flavours (ISDF, DF, full ERIs) |
| `12_evgw.py` | the eigenvalue-self-consistent loop: cycle 1 is G0W0, the fixed point sits above it |
| `13_solvated_gw_bse.py` | GW and BSE in a continuum, with the ground-state and response halves separated |
| `14_cp2k_aug_molopt.py` | CP2K's aug-SZV-MOLOPT-ae basis with its RI tier, read from CP2K at run time; G0W0 and dense BSE |
| `15_excited_state_geometry_optimization.py` | the adiabatic S1-T1 gap (`calc_adiabatic_gap`): S1 and T1 each relaxed to its own minimum, with each state's vertical and emission energy, dense vs cubic-scaling ISDF/SOP |
| `16_numerical_hessian_from_gradient.py` | a vibrational analysis built by central-differencing the analytic gradient, cross-checked against pyscf's own analytic Hessian |
| `17_spin_orbit_coupling.py` | <S1\|H_SO\|T1/T2> at both relaxed minima from `15`'s adiabatic gap (El-Sayed's rule), plus the Herzberg-Teller dV/dq scan over the ground-state modes that finds the promoting mode |
| `18_periodic_slab_gw.py` | the continuum of `13` for a periodic **slab** — electrolyte above, metal electrode below |
| `19_ee_adc.py` | electronic-excitation ADC(2)/ADC(3): spin-free, matrix-free, DF, and the singlet and triplet channels |
| `20_vibronic_band_shape.py` | formaldehyde S1: both minima, Huang-Rhys factors by the gradient and the displacement route, and the absorption and emission bands at 300 K with their FWHM (eV, cm^-1, nm) and Stokes shift (`band_shape`) |
| `21_ee_fold.py` | the folded EE solver: ADC(2), GF2 and the one-doubles-set BSE@GW of Monino and Loos (2023) solved on the singles space, one Davidson for every root at its own frequency with a Newton polish per root, the folded ADC(2) roots beside the full solve; `fold=True`, the tiled density-fitted fold for large molecules, in the gas phase and in toluene |
| `22_rpa_downfolding.py` | downfolding onto the pi space of ethylene (2,2) and benzene (6,6): one low-level run per method and route, HF (CASCI) and RPA with bare, cRPA, cRPA_ph and mRPA screening, with and without the environment self-energy Sigma^E (`sigma='srg'`), on the casida, imaginary-frequency and space-time routes, the E_0 breakdown and the lowest singlet and triplet excitation energies |
| `23_unrestricted_downfolding.py` | downfolding from an unrestricted reference: the OH radical on UHF/cc-pVDZ with one active space per spin, (N_alpha, N_beta) = (3, 2) in four orbitals; HF (UCASCI) and RPA with bare, cRPA, cRPA_ph and mRPA screening, cRPA with the environment self-energy of each spin, on the Casida, imaginary-frequency and space-time routes; the terms of E_0, the two lowest states from `fci.direct_uhf` and <S^2> of each from the alpha-beta overlaps |
| `24_gw_bse_many_nodes.py` | S1, T1 and Delta-E_ST by BSE@G0W0 the way a large molecule runs over many nodes: an LRC-wPBEh ISDF mean field, its fit reused for the GW and BSE factors, G0W0 on every orbital with the singlet BSE in one call, the triplet on the same W(0); the `srun` line and the environment for four nodes |
| `25_ucc_satellites.py` | satellite states of the water cation named by symmetry and dominant 2h1p configuration: the labelled satellites of IP-UCCSD on 1h + 2h1p, and the same labels on Dyson-UCCSD with 2h1p + 2p1h satellites, whose cation roots are interior eigenvalues found by the harmonic Davidson |
| `26_ucc_ip_ea.py` | ionization potential and electron affinity of water by UCCSD: IP-UCCSD on 1h + 2h1p and 1h + 2h1p + 3h2p, Dyson-UCCSD for the IP and the EA from one matrix with their pole strengths, and pyscf EOM-IP/EA-CCSD on the same reference for comparison |
| `27_quasiparticle_schemes.py` | the first excited singlet of formaldehyde and the force on it with the switched, diagonal, full and linearized quasiparticle schemes, and with the self-energy from the pole model, a Padé continuation and the exact poles |
| `28_solvated_excited_states.py` | absorption and emission in the gas phase, toluene and water: the self-consistent solvation loop beside the one-shot scheme |
| `29_solvated_excited_state_minimum.py` | an excited state relaxed in a solvent, the optimization stored after every step and resumed from a file |
| `30_vibrations_in_gas_and_solvent.py` | harmonic frequencies of water: the dRPA ground state analytically and by differences, an excited state, and a solvent whose slow part follows or is held |
| `31_vibrational_circular_dichroism.py` | infrared intensities, dipole and rotational strengths of hydrogen peroxide and of its mirror image |
| `32_steom_gw_bse.py` | excitation energies by STEOM-GW-BSE on two surfaces, the analytic force against a finite difference, and an open-shell molecule |
| `33_triplet_annihilation.py` | the coupling of two triplets to an excited singlet on diabatic BSE@GW states, and a rate |
| `34_crystal_gw_bse.py` | the gap of diamond by G0W0 with and without the term a finite k-mesh misses, its lowest singlet and triplet excitons, and the RPA energy |
| `35_metal_quasiparticles.py` | quasiparticle levels of aluminium relative to the Fermi level, and the eigenvalues of the quasiparticle Hamiltonian between the bands |
| `36_metal_slab.py` | levels of a layer of hydrogen, a model metal, with and without the screening of long waves, and how well the k-mesh knows the Fermi surface |
| `37_periodic_scgw.py` | self-consistent GW with k-points, without and with a vertex correction |

The auxiliary basis is a choice, not a detail. `<basis>-ri` is an MP2
correlation-fitting set for occupied-virtual products, while J, K and the BSE
direct term contract `(ij|ab)` — occupied-occupied against virtual-virtual.
Fitting those in `-ri` puts 21 meV between DF and the exact tensor at cc-pVDZ
and 6 meV at cc-pVTZ, where `-jkfit` gives 2 meV. `11` therefore passes
`-jkfit`, and passes it to the separable fit as well: that side does not read
the mean field's auxiliary basis, and mismatching the two costs more than
either route's own error.

`09` and `10` still use `-ri`. They print no DF-against-exact comparison, so the
choice is invisible there, but it is the same trade. The library default stays
`<basis>-ri` because the shipped ISDF radii are keyed on the auxiliary basis and
`-jkfit` rows exist only for H and O at cc-pVDZ; with `-jkfit` as the default,
every other configuration would be a grid the table has no row for, which is
refused unless its run-time optimization is declared (`11` declares it).

## Choosing a route

**Quasiparticle energies** → `calc_qp_energy(mf, state='homo')`: the Casida
route with density fitting, `polarizability='RPA'`, i.e. plain G0W0. `mode=`
swaps in the low-scaling routes (`'imagfrequency'`, `'space-time'`), both of
which require `df=True`; `df=False` gives the 4-center Casida reference. See
`10_gw_routes.py`.

**Excitation energies** → `solve_bse_isdf(mf, mol, nocc, numerics=...)`: a
matrix-free Davidson BSE on a separable (ISDF) factorization, `qp='G0W0'`, so
it runs its own GW and returns BSE@G0W0. The `Numerics` object names the
interpolation grid (or pass `factors=`) and the number of roots. It is ISDF
whatever the mean field is; the dense A/B route is the reference, not the
production path. See `11_bse_davidson_vs_dense.py`.

**Closed shell** → `ADCSolverRestricted` (spin-free). Add `B_aa=` for DF once the
dense ERI stops fitting. **Open shell** → `ADCSolver` (spin-orbital).

**EN** is ADC(3) only. Pass the same `u2_denom_dress` dict to both the solver and
the static correction — dressing one and not the other silently mixes methods.

- `spin_adapted=True` + `shift='sum'` (2J−K): production. `'mean'` (J−K/2) and
  `'opposite'` (J) are the other weightings.
- `singles=False` dresses the doubles only — the calibrated variant.
- `singles='screened'` replaces the bare CIS/BSE diagonal J−K by the
  RPA-screened J_W−K (restricted only): see `08_en_adc3_screened_singles.py`.

`ADCSolver.u2_denom_dress` raises: its U^(2) blocks are a merged form that is
only valid for the bare amplitude.

## Expected output

```
01  IP = 12.225 eV   Z = 0.936
02  IP = 12.226 eV   Z = 0.936   (DF)
03  IP = 11.875 eV   Z = 0.929   (EN, spin-adapted)
04  G0W0 IP = 12.159 eV
05  IP = 12.493 (GW@BSE), 12.770 (GWGammaInf), 12.922 (PSD1), 12.636 (PSD2)
    eV against EOM-IP-CCSD 12.637 eV
06  IP =  8.965 eV   Z = 0.953   (UHF / spin-orbital)
09  E(ISDF-SCF) = -76.02788684 Ha   G0W0 HOMO = -12.158 eV   (space-time)
    BSE@G0W0 = 8.444, 10.511, 11.100 eV
10  G0W0 HOMO = -12.159 eV on every route on the HF reference (Casida with
    full ERIs and three-index, imaginary frequency, space-time), -12.158 eV
    on space-time over the ISDF SCF
11  BSE@G0W0 = 8.492, 10.543, 10.965, 13.026 eV  (DF; cc-pVTZ, cc-pVTZ-JKFIT)
    all five routes within 3 meV: Davidson == dense to the printed digits,
    ISDF-DF 2 meV, DF-full 2 meV
14  G0W0 HOMO = -9.737 eV   LUMO = 1.688 eV   BSE@G0W0 = 2.748, 6.126, 7.194 eV
    (formaldehyde, aug-SZV-MOLOPT-ae, 116 auxiliary functions at Delta-I 1e-4)
15  vertical/emission S1 = 4.518/3.545 eV, T1 = 3.721/2.303 eV, Delta-E_ST
    (adiabatic, S1-T1) = 0.862 eV (dense); ISDF/SOP agrees to 6-17 meV on
    the vertical and emission energies and 2 meV on Delta-E_ST
    (formaldehyde/cc-pVDZ, n->pi* S1 and T1)
16  frequencies 1802.87, 3959.80, 4056.93 cm-1, exact against pyscf's own
    analytic Hessian (water/cc-pVDZ RHF)
17  Delta-E_ST (adiabatic) = 0.852 eV; <S1|H_SO|T1> = 0.002 cm-1 at R*_S1
    and 0.21 cm-1 at R*_T1 (n->pi*/n->pi*, same configuration, nearly
    forbidden by El-Sayed's rule); <S1|H_SO|T2> = 42.7 and 40.6 cm-1
    (n->pi*/pi->pi*, different configuration); the Herzberg-Teller scan over
    the 6 ground-state modes puts the largest |dV/dq| = 0.17 cm-1 at 1326
    cm-1, the out-of-plane wag -- the textbook promoting mode for this
    channel -- against 0.00-0.04 cm-1 for the rest (formaldehyde/aug-cc-pVDZ,
    the dense BSE@GW route on Hartree-Fock)
18  HOMO +0.309 eV / LUMO -0.427 eV  (H2 slab, water | metal electrode)
19  adc2: S1 = 6.979 eV   T1 = 6.646 eV   E_ST = 0.333 eV
    adc3: S1 = 7.861 eV   T1 = 7.417 eV   E_ST = 0.444 eV
    (water/aug-cc-pVDZ, density-fitted)
24  S1 = 3.565 eV   T1 = 2.782 eV   Delta-E_ST = 0.783 eV   (1 rank)
    (formaldehyde/aug-cc-pVDZ, LRC-wPBEh, ISDF G3; the same on any rank count)
25  2 2B1 (3a1)-1(1b1)-1(4a1)1  IP-UCCSD 32.598 eV  Dyson-UCCSD 32.598 eV
    2 2A1 (1b1)-2(4a1)1         IP-UCCSD 32.070 eV  Dyson-UCCSD 32.068 eV
    (water/6-31G, 1s frozen, two commutators, 1h + 2h1p and 2h1p + 2p1h)
26  IP-UCCSD kmax=2 IP = 12.040 eV, kmax=3 IP = 11.843 eV
    Dyson-UCCSD IP = 12.046 eV (pole strength 0.937), EA = -5.196 eV (0.978)
    EOM-IP-CCSD IP = 11.644 eV, EOM-EA-CCSD EA = -5.185 eV (pyscf)
    (water/6-31G, 1s frozen, two commutators; the 6-31G anion is unbound)
```

The outputs of `27` to `37` are quoted on the pages that explain them; the guide in
[docs/index.md](../docs/index.md#which-feature-for-which-question) names the page of each.

## Large systems

`09_isdf_gw_space_time.py` is the production route once the dense `cderi` stops
fitting: the SCF and the GW share ONE separable (ISDF) factorization, which is
both the cheaper choice and the correct one — pairing factors from one fit with
a screened interaction from another stays self-consistent and silently moves the
spectrum. `24_gw_bse_many_nodes.py` is the same route for S1, T1 and Delta-E_ST
spread over many nodes. Pass `freq_block=` or `scratch_dir=` to `solve_qp_energy_space_time`
when even the frequency-axis W does not fit; the answer is unchanged.

## Periodic slabs

`SlabDielectricEnvironment` + `build_dfintegrals_screened`
(`src/SingleReference/Periodic/pbc_solvent_screening.py`) are the periodic
counterpart of the PCM continuum in `13`. A 3D crystal has no outside, so there
is no cavity; a slab does — the environment fills the vacuum. The closed cavity
is replaced by an **image-charge boundary condition** at each planar interface,
which is exactly rank 2 per in-plane momentum, so it enters the RI-V metric as a
rank-2 update of `J(q)` and `B(q)`. Everything downstream reads only
`PBCDFIntegrals.L`, so screened RPA / W^Q / BSE / Σ_c all follow.
`eps_bot=np.inf` is a metal electrode; `eps_top=solvent` is the electrolyte.

Slab-specific requirements: a non-negative Coulomb kernel (use the damped
kernel from `pbc_rpa_damping` — pyscf's `get_coulG` is negative at G=0 for
`dimension < 3`, and `low_dim_ft_type='inf_vacuum'` breaks pyscf's own
periodic SCF), and a cavity that encloses the density
(`leaked_density_fraction`). The single in-plane channel at q∥+G∥ = 0 is
dropped — a mixed-representation head cannot be regularized against a
G-diagonal `coulG`; see the module docstring.
