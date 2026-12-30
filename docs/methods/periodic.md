# Periodic systems

**Periodic** — the k/q-point counterparts of the RPA, BSE and GW routes, in
`src/SingleReference/Periodic`. Built on a converged KRHF/KRKS mean field
with density fitting; restricted (closed-shell) references only.

Two factorizations:

- **GDF / RI-V** (`pbc_integrals`, `pbc_casida`, `pbc_rpa`, `pbc_self_energy`)
  — builds explicit complex three-center integrals per momentum transfer.
  The validated reference route: checked against pyscf's `krgw_ac` and by
  supercell folding. Memory grows as N_k², so it caps out at modest meshes.
- **ISDF / THC** (`pbc_isdf`, `pbc_isdf_rpa`, `pbc_isdf_gw`, after Yeh and
  Morales, JCTC 2024, 20, 3184) — separable in the k-index, O(N_k). The
  production route: `rpa_ecorr_thc` and `qp_energy_thc` are its entry points.
  At a temperature, `rpa_ecorr_thc(route='time')` returns the correlation part
  of the grand potential as a Matsubara sum, for gaps and smeared metals alike;
  `route='frequency'` is the T = 0 integral and is incomplete on a smeared metal
  (it lacks the static Fermi-surface term).

In a nearly linearly dependent basis pyscf drops combinations of the basis
functions. The one-shot routes then work with the orbitals that are left and say
how many are missing, so `x` of `get_exchange_minus_vxc` and the levels of the
integrals have fewer columns than `mf.mo_energy`.

Often a k-point keeps fewer orbitals than another, above all in a metal. RPA,
G0W0, BSE, the Fermi level and the quasiparticle Hamiltonian take that. Arrays with one entry per level are then
as long as the largest number, and hold NaN where a k-point has no orbital:

```python
d = PBCDFIntegrals.from_scf(cell, mf)
d.norb                      # orbitals at each k-point, for example [27, 28, 28]
np.isnan(d.mo_energy)       # the places without one
```

A matrix between bands, such as H(k), has rows and columns of NaN there.

Such a place is in no electron-hole pair, and a level asked for there is refused.
Levels and occupations that you hand in may hold anything in it. A NaN for a level
that has an orbital, such as a quasiparticle level that was not found, is refused.
A chemical potential or an energy range that you work out yourself has to leave such
places out, for example with `np.nanmax(d.mo_energy)`: `np.max` gives NaN there, and a
number that you have put into such a place counts as a level.
Self-consistent GW takes another number at another k-point too. `KPointDlinGWGammaInf`
refuses it, since its Dyson equation has matrices of one size.

The k-mesh may start at any point: `cell.make_kpts(..., with_gamma_point=False)`
works on every RPA route. The RPA routes and `qp_energy_thc` refuse a mesh that
lacks -k for some k (`scaled_center`), and those that run in imaginary time
refuse k-points in another order than that of `make_kpts`.

**Integrals** (`pbc_integrals`)
- `PBCDFIntegrals.from_scf` reads the k-point GDF 3-center integrals the same
  way `krgw_ac` does, then repacks them by momentum transfer `q`:
  `L[q][ki]` holds the factor for the pair `(ki, ki+q)`.
- It reads three-dimensional cells only. The Coulomb metric of pyscf's truncated
  2D kernel has a negative part, which `L` cannot carry: such a cell is refused,
  and a slab takes a damped kernel (see Slabs).
- `build_dfintegrals_coulG`, `build_dfintegrals_screened` and `ri_rpa_ecorr` make
  their own fit, in reciprocal space, and take its basis as `auxbasis`. The default,
  `'even-tempered'`, is made from the orbital basis
  (`pbc_rpa.even_tempered_fitting_basis`): for each element all angular momenta up to twice
  the largest of the orbital basis, with exponents a factor of 2 apart over the range of
  the products. Any basis that pyscf knows can be named instead, such as `'weigend'`.
  `from_scf` takes the fit of the mean field as it is.
- `build_dfintegrals_coulG` works on the plane-wave mesh of the cell, which pyscf makes for the steepest function of the
  orbital basis. With core functions in the basis and vacuum in the cell these are millions of plane waves, and
  the integrals take hours and tens of GB: a warning says so before the work starts (`'pbc_fit_cost'`). `mesh=` takes a
  smaller mesh, for example that of the interpolation points; compare two.
- **What the default changes against `'weigend'`**, which is made for the Coulomb energy and
  does not grow with the orbital basis (PBE orbitals, no q -> 0 term, meV):

  | crystal, k-mesh, orbital basis | functions | RPA energy per cell | G0W0 gap at Γ | lowest singlet | largest change of a singlet below 40 eV |
  |---|---|---|---|---|---|
  | Si, 2x2x2, gth-dzvp | 102 -> 150 | -38 | +9 | +2.5 | +24 |
  | Si, 3x3x3, gth-dzvp | 102 -> 150 | -30 | +5 | +1.0 | +8 |
  | Si, 2x2x2, gth-tzv2p | 102 -> 200 | -82 | +12 | +2.5 | +29 |
  | LiF, 2x2x2, gth-dzvp | 98 -> 158 | -67 | +13 | +0.1 | +4 |

  In a minimal orbital basis there is nothing to gain: diamond in gth-szv, 2x2x1, +0.6 meV in the RPA
  energy per cell. Against a basis three to four times as large, the default is off by up to 3 meV in the RPA energy
  and in these singlets, and by 0.3 meV in the gap. The build takes a few percent longer at most, since the
  transforms of the orbital products cost far more than the fit.
- Not tested for transition metals, where the d and f shells of the orbital basis bring
  fitting functions of high angular momentum and their number grows most.
- Fitting functions on neighbouring atoms can be linear dependencies of each other, the more so
  the denser the crystal and the larger the orbital basis. Combinations with an eigenvalue of the
  Coulomb metric below 1e-10 of the largest (`PBC_METRIC_EIG_FLOOR`) are left out.
  That is usual and no sign of an error, so nothing warns: none for Si and 3 of 158 for LiF in the
  table, 22 of 224 for LiF in gth-tzv2p. `fit` of the integrals holds the number at each
  transfer, with the basis and the number of functions.
- Everything downstream reads only this `L` — the single chokepoint that lets
  a damped or screened kernel (see Slabs) swap in with no other change.

**RPA / Casida** (`pbc_casida`, `pbc_rpa`)
- `build_chi0_aux` gives the transfer-q polarizability Pi0^q, matched to
  `krgw_ac.get_rho_response` to machine precision — the momentum-bookkeeping
  oracle used throughout.
- `build_rpa_matrices` gives the complex-Hermitian Casida blocks A(q), B(q),
  following the time-reversal-adapted formulation of Sander, Maggio and
  Kresse (PRB 92, 045209).
- `pbc_rpa.ri_rpa_ecorr` gives the RPA correlation energy from an explicit
  `coulG_fn` kernel — the seam that Coulomb damping (Slabs) hooks into.
  It and `ri_rpa_ecorr_from_dfints`, which starts from built integrals, take
  smeared and unsmeared metals and read the temperature from the mean field.
  Use Fermi smearing for a metal. Without it the energy depends on which levels
  the mean field happened to fill, and every RPA driver warns when their number
  changes with the k-point. It stops only where the response is not defined: a
  filled and an empty level of equal energy, or another filling at -k than at k.
  A frequency grid too narrow for the transitions warns, and so do occupations
  that do not hold the electrons of the cell.

**Self-energy** (`pbc_self_energy`)
- `sigma_c_diag` / `sigma_vertex_diag` build the diagonal G0W0 self-energy
  (plain, or GWΓ∞/PSD1 vertex-corrected) from the RPA or BSE excitons at
  each q. `sigma_c_matrix` gives the plain one between all bands, for small cells;
  over interpolation points that is `pbc_isdf_gw.BandMatrix`.
- `qp_energy_g0w0` solves the quasiparticle equation for its root with the
  root finder of the molecular routes (the root of largest pole strength Z),
  not by linearizing about the mean-field level. It returns a dict that also
  says how many roots the window holds: on a metal the spectral weight may be
  split between several.
- A subtle normalization trap: the BZ q-average and the response's own
  1/nkpts are two separate factors, easy to conflate. Only
  `tests/test_pbc_sigma_folding.py`'s supercell-folding check catches it — a
  single-k test cannot.

- `get_exchange_minus_vxc` takes the exact exchange from the integrals of the
  mean field. A slab needs a Coulomb kernel of its own: hand the same `coulG_fn`
  to it as to the correlation. `qp_energy_thc(coulG_fn=...)` does so itself.
  What it returns, `x`, goes to the quasiparticle equation as `x[k, n]`; a further
  static term, as the reaction field of a solvent, is added to it:
  `x[k, n] + sigma_solvent`. `exchange_minus_vxc_matrix` is the same between all bands.

- A Hartree-Fock or hybrid mean field made with `exxdiv='ewald'`, pyscf's
  default, has part of the Madelung constant in its occupied levels, while the
  exchange of G0W0 has none by default. The quasiparticle equation is then solved
  in the convention of the levels, and the result moved to that of the exchange.

**What a finite k-mesh misses in G0W0 and the BSE**
- The one-shot routes (`qp_energy_thc`, `qp_energy_g0w0`, the BSE) have by
  default no q -> 0 term in the screened interaction, and with `exxdiv=None` none
  in the exchange. In three dimensions the error falls only as N_k^(-1/3). It is set by
  the Madelung constant xi of the k-mesh (3.0 eV for silicon on 4x4x4) and the
  dielectric constant eps; the warning gives xi for your mesh.
- `head=True` adds the term in all of them, for a three-dimensional insulator on a
  mesh of more than one k-point:

  ```python
  mf = scf.KRHF(cell, kpts).density_fit().run()          # exxdiv='ewald', pyscf's default
  levels = qp_energy_thc(cell, mf, exxdiv='ewald', head=True)

  d = PBCDFIntegrals.from_scf(cell, mf)                  # the density-fitted route
  x = get_exchange_minus_vxc(mf, exxdiv='ewald')
  level = qp_energy_g0w0(d, solve_rpa_all_q(d), 0, 3, exchange_minus_vxc=x[0, 3], head=True)
  ```

  The exchange has to hold the Madelung constant that the term screens, so it is
  refused without `exxdiv='ewald'`, and so is a Hartree-Fock or hybrid mean field
  made without it: its gap is too small already. A metal is refused as well, and so
  is a mesh too coarse to extrapolate the inverse dielectric constant to q -> 0,
  where the fit gives a value outside (0, 1); the value is returned as
  `eps_inverse`. What the mesh still misses falls as 1/N_k. For a slab see
  **Slabs** below.
- In the BSE the term is one constant, the Madelung constant of the screened
  interaction, off every excitation in the Tamm-Dancoff form and at least that in
  the full one. `KPointBSE.from_integrals(..., head=True)` has it; for
  `solve_bse_all_q` hand in what `pbc_head.with_static_head` returns. Use levels
  that hold the constant of the exchange: Kohn-Sham levels, Hartree-Fock levels
  with `exxdiv='ewald'`, or G0W0 levels made with `head=True`.
- The excitons at zero total momentum are transverse, the ones light excites: the
  exchange between electron and hole has no G = 0 term, and none is missing. A
  small finite momentum along the transition dipole gives the longitudinal one.
- Errors without the term, calculated minus converged, to first order and for a
  quasiparticle weight Z of 1; from a Kohn-Sham start those of G0W0 are Z times as
  large:

  | exchange | occupied levels | empty levels | gap |
  |---|---|---|---|
  | `exxdiv=None` | +(xi/2)(1 + 1/eps) | +(xi/2)(1 - 1/eps) | -xi/eps |
  | `exxdiv='ewald'` | -(xi/2)(1 - 1/eps) | +(xi/2)(1 - 1/eps) | +xi (1 - 1/eps) |

  For silicon on 4x4x4 the gap is about 0.25 eV too small with `None` and 2.8 eV
  too large with `'ewald'`: without `head=True` keep `None`, and extrapolate over
  meshes. The levels themselves are off by up to 1.6 eV with `None`.
- Excitation energies are too high by xi/eps with Kohn-Sham levels or with
  Hartree-Fock levels that hold the constant, too low by xi (1 - 1/eps) with
  Hartree-Fock levels without it. G0W0 levels made with `None` carry about the
  opposite of the first error, so with them most of it cancels.

**Self-consistent GW** (`pbc_scgw`, `pbc_scgw_sigma`, `pbc_scgw_vertex`,
`pbc_head_limit`)
- `scgw_k(mf)` iterates the full matrix Green's function in the Bloch atomic
  orbitals to self-consistency on imaginary-axis IR grids, after Yeh,
  Iskakov, Zgid and Gull (PRB 106, 235104). Insulators and metals; the
  result gives the Galitskii-Migdal energy per cell and the band edges at
  every k-point. An edge is `nan` where a k-point has no band on that side of
  the chemical potential, and `band_gap()` of a metal is `(nan, nan)`.
- Set `head=True` for physical band energies: it adds the q -> 0 head of the
  screened interaction. Without it the gap is too large by most of the
  Madelung constant of the exchange, several eV on a small mesh, and the run
  warns. The mean field needs `exxdiv='ewald'`. `symmetry=True` sums the
  irreducible momentum transfers only. Of a relaxed structure printed to a few
  decimals it uses the operations that hold exactly, and warns when it leaves
  some out.
- The head is for three-dimensional cells (`pbc_head_limit`). In a crystal
  that is not cubic the dielectric function depends on the direction, and the
  k-mesh has to show it along each one: 3x3x1 of a hexagonal crystal is
  refused, and so is 2x2x2 of a strongly layered one. Take more divisions.
- `vertex=True` adds the static GWGammaInf vertex, held fixed while the GW
  cycle converges and then rebuilt. By default it is dense in the pair space
  of each momentum sector, so it suits small cells and meshes.
  `Numerics(pbc_scgw={'vertex_solver': 'tau'})` solves the same equation
  iteratively (`pbc_scgw_vertex_tau`) and stores no matrix in the pair space.
  `head=True` reaches the static W of both.
- `Numerics(pbc_scgw=...)` holds the temperature and every tolerance.

```python
from pyscf.pbc import gto, scf
from src.SingleReference.Periodic.pbc_scgw import scgw_k

cell = gto.M(a='0 2.715 2.715; 2.715 0 2.715; 2.715 2.715 0',
             atom='Si 0 0 0; Si 1.3575 1.3575 1.3575',
             basis='gth-szv', pseudo='gth-pade')
mf = scf.KRHF(cell, cell.make_kpts([2, 2, 2])).density_fit().run()
res = scgw_k(mf, head=True)
print(res.energy, res.band_gap())       # Ha per cell; (gap, direct gap), Ha
```

**One-shot GWGammaInf** (`pbc_dlin`, `pbc_head`, `pbc_riccati`, `pbc_exchange_grid`)
- `KPointDlinGWGammaInf(mf)` solves the BSE at every momentum transfer, builds
  the vertex-corrected self-energy from the excitons, and adds it to the Fock
  operator of its own linearized density matrix. Insulators only.
- Set `head=True` for physical numbers: it adds the q -> 0 head of the screened
  interaction. Without it the excitation energies and gaps carry an error of
  the order of the Madelung constant, and the class warns. `symmetry=True` adds
  the point group of the k-mesh. The transfers are spread over MPI ranks inside
  `distributed(comm)`.
- Never join orbitals, amplitudes, excitons or integrals of two separate runs.
  Each run chooses the phases of its orbitals and the mixing of degenerate
  levels anew, so the joined result is wrong. If two runs must share their
  orbitals, pass `start=first.start` to the second.
- `updated_start()` turns the corrected Fock operator into the next start.
  After a few updates a Hartree-Fock and a PBE mean field give the same gap.
- `Numerics(pbc_dlin={'per_orbital': 16})` solves the BSE in a subspace of 16
  space-time vectors per orbital, whose size does not grow with the k-mesh.

**ISDF / THC** (`pbc_isdf`, `pbc_isdf_rpa`, `pbc_isdf_gw`)
- `build_isdf_kpts` picks interpolation points by pivoted Cholesky on the
  pair-density Gram matrix and fits interpolating vectors, giving a THC
  factorization separable in k. The points come from zero momentum transfer; on a
  mesh without Gamma (or another k = -k) they are continued until every transfer
  is complete, or a warning says that more are needed.
- Needs a pseudized (`gth-*`) basis: an all-electron uniform grid would need
  to be impractically fine (Zhu, Yeh, Morales et al., JCTC 2026, 22, 2904).
- `pbc_isdf_rpa` / `pbc_isdf_gw` build the RPA polarizability and GW
  self-energy from it in imaginary time, with the k-sum done as an FFT.
- The self-energy needs a *wider* tau range than the polarizability alone,
  since Σ = -G·W̃ is a product of decay rates. `qp_energy_thc` resolves and
  checks this automatically — call it rather than the pieces directly.
- `build_isdf_kpts_symm` adds an IBZ reduction over the space group for large
  meshes (Yeh & Morales, Sec. 4); symmorphic groups only.

**Metals** (`pbc_occupations`, `pbc_isdf_gw`)
- `pbc_occupations` builds the response from occupation-weighted ordered
  pairs instead of a fixed occ/virt partition. The periodic polarizability,
  Casida blocks, W and Σ_c all use it, for insulators and metals alike. It
  stays Hermitian for any occupation that is monotone in energy — verified,
  not assumed.
- `sigma_c_matsubara_thc` builds the self-energy on a fermionic Matsubara
  grid, via the same intermediate-representation sampling used in
  [Finite temperature](finite-temperature.md) (Shinaoka et al., PRB 96,
  035147; Li, Wallerberger, Chikano, Yeh, Gull, Shinaoka, PRB 101, 035144).
- QP energies are solved for their root, never linearized — linearization is
  unstable near a Fermi surface.

**Slabs** (`pbc_slab_limit`, `pbc_rpa_damping`, `pbc_smallq`, `pbc_solvent_screening`)
- `pbc_slab_limit.make_coulG_slab(cell, kmesh)` is the Coulomb kernel to use for
  a slab (`cell.dimension = 2`). The interaction diverges as 2π/q, and pyscf drops
  the divergence. This kernel puts in its place what the sum over the k-mesh
  misses, for every pair of heights. Its exchange has the constant of
  `exxdiv='ewald'`. The slab must be thinner than half of the cell height, and the
  supercell of the k-mesh not much longer than wide. The kernel belongs to one
  k-mesh and one cell, its height included: make a new one for another.
- The exchange between electron and hole at zero total momentum is no sum over the
  k-mesh. It takes the limit of the kernel, which `build_dfintegrals_coulG`
  and `build_dfintegrals_screened` put into the integrals as a second set of factors.
- That is the bare interaction. The screened one of a slab with a gap lacks the
  screening of the divergence, an error that falls as 1/N_k once 2π a R is small, with a
  the polarizability of the layer (in bohr; 1 + 2π a q is its dielectric function)
  and R the radius of the Brillouin-zone cell around q = 0. The gap of G0W0 is too
  large without it, and the run warns. `head=True` adds it, off by default:

  ```python
  kernel = make_coulG_slab(cell, kmesh)
  levels = qp_energy_thc(cell, mf, coulG_fn=kernel, head=True)      # mf with exxdiv='ewald'
  ```

  The polarizability is extrapolated from the smallest transfers of the mesh, for
  each frequency, along each direction that the crystal tells apart. In
  `KPointBSE.from_integrals(..., head=True)` the same term, at zero frequency, takes
  the binding that is too strong without it off every exciton, with the
  integrals of that kernel or of `build_dfintegrals_screened`. A metal slab has
  another term, below. Refused is the spectral route `qp_energy_g0w0`, whose sum over excitons
  does not have the poles of this term.
- `pbc_rpa_damping` is the alternative: an AUTO Fermi-Dirac damped Coulomb kernel
  (Förster et al., JCTC 2025, 21, 9347), which also removes the Γ-point divergence
  pyscf's bare kernel has for `cell.dimension < 3`. The damping radius tracks
  the k-grid's Nyquist radius, so it vanishes as the mesh is refined;
  `check_low_dim_support` verifies the damping range still fits the vacuum
  that the thickness of the slab leaves.
- `pbc_smallq` gives the 2D small-q physics a metallic slab needs, instead of
  a 3D Drude head — Stern's constant 2D polarizability (PRL 18, 546 (1967)).
- `pbc_solvent_screening` embeds a dielectric environment around the slab
  (electrolyte, a metal electrode, or both) as a rank-two update to the RI-V
  metric — the periodic form of Duchemin, Jacquemin and Blase, J. Chem.
  Phys. 144, 164106 (2016). RPA, W, BSE and Σ_c all pick up the screening
  through the same `L`. See `examples/18_periodic_slab_gw.py`.
- The environment and the bare interaction are both long-ranged, so
  `build_dfintegrals_screened` takes the kernel of `make_coulG_slab` and refuses
  a damped one. The image-charge shift of a level then holds its part at zero
  in-plane momentum, which is most of it on small cells and coarse k-meshes.

**The BSE at zero total momentum without a matrix** (`pbc_bse_action`,
`pbc_bse_operator`)
- The matrix over all pairs of all k-points outgrows memory soon. `KPointBSE` can
  apply it to vectors instead, singlet or triplet, Tamm-Dancoff or full, with filled,
  empty and partly filled levels. The screened interaction then stands on
  interpolation points, and the sum over k-points is a Fourier transform over the
  mesh:

  ```python
  import numpy as np
  from pyscf.pbc import gto, scf
  from src.fragments.kpoint_pairs import KPointPairs
  from src.fragments.partition import FragmentPartition
  from src.SingleReference.Periodic.pbc_bse_action import static_interaction
  from src.SingleReference.Periodic.pbc_bse_operator import KPointBSE

  cell = gto.M(a=np.diag([4.0, 4.0, 3.0]), basis='gth-szv', pseudo='gth-pade',
               atom='H 0 0 0.2; H 0.2 0 0.9; He 2.0 0.1 0; He 2.1 0 1.5')
  mf = scf.KRHF(cell, cell.make_kpts([1, 1, 3]), exxdiv=None).density_fit().run()
  pairs = KPointPairs.from_mf(mf, [[0, 1], [2, 3]], floor=0.3)   # H2 and the He chain

  w = static_interaction(mf, alpha=12)                 # 12 points per orbital
  k = KPointBSE.from_points(w, pairs, spin='triplet')
  lowest = FragmentPartition.build(k, pairs, sites={0: 1}).a_eff   # the exciton of H2, Ha
  ```

- `static_interaction` needs the mean field alone, no density-fitted integrals; hand
  it `make_coulG_slab(cell, kmesh)` as `coulG_fn` for a slab, and `head=True` for the
  q -> 0 term of an insulator. `KPointBSE.from_integrals(..., matrix_free=True)` fits
  integrals that exist already, those with an environment too.
- The screening always belongs to the mean field. The pairs may have other levels
  (`energies`) or other orbitals: `quasiparticle_states(mf, h)` makes those of a
  quasiparticle Hamiltonian, whose eigenvalues are then the levels, with nothing to
  add to them.
- With `pairs=None` the vectors run over all pairs of the orbitals and are complex.
  This is the form for a metal, and `src.fragments.spectral_fold` takes it. The full
  problem of a metal need not be stable: `CasidaInstability` says so, and
  the Tamm-Dancoff form still runs.
- Check the number of points: elements move by some 10 meV with too few, or with a
  plane-wave grid that is too coarse for the products of the orbitals.
- `matrix_free=True` fits the electron-hole exchange of a singlet as well. For a layer
  of lithium and sodium (gth-szv, 4x2 k-points) that moved an element of 1.1 eV by
  3 meV. 30 points per orbital in the place of 20 changed nothing; a finer grid to
  choose them from did: `pbc_dlin.exchange_spacing` of 0.25 bohr gave the 3 meV, and 0.4
  bohr 4 meV. The triplet, which has the screened part alone, was right to 0.3 meV.

**An excitation of a molecule on a metal** has no block of its own in orbitals split
into filled and empty ones. `src.fragments.metal_diabats` makes it from orbitals
localized over all bands, and `src.fragments.spectral_fold` folds in every other pair
as a function of energy:

  ```python
  import warnings
  import numpy as np
  from pyscf.pbc import dft, gto
  from pyscf.pbc.scf import addons
  from src.fragments.metal_diabats import MolecularOrbitals, metal_diabats, molecular_pairs
  from src.fragments.spectral_fold import spectral_fold
  from src.SingleReference.Periodic.pbc_bse_action import static_interaction
  from src.SingleReference.Periodic.pbc_bse_operator import KPointBSE

  warnings.simplefilter('ignore')
  ladder = [('H', (1.1 * i, y, 0)) for y in (0, -1.3) for i in range(3)]
  cell = gto.M(a=np.diag([3.3, 16.0, 12.0]), atom=[('H', (0, 2.0, 0)), ('H', (0, 2.75, 0))] + ladder,
               basis='gth-szv', pseudo='gth-pade', verbose=0)
  mf = dft.KRKS(cell, cell.make_kpts([4, 1, 1]), xc='lda,vwn').density_fit()
  mf = addons.smearing_(mf, sigma=0.03, method='fermi').run()

  bse = KPointBSE.from_points(static_interaction(mf, alpha=12, ke_cutoff=30), energies=mf.mo_energy)
  orbitals = MolecularOrbitals.from_mf(mf, [[0, 1], list(range(2, 8))])
  pairs = molecular_pairs(orbitals, bse.pairs.transitions)
  diabats = metal_diabats(bse, orbitals, pairs, 1)
  e = diabats.energies[0]
  fold = spectral_fold(bse, diabats.p, omega0=e, cutoff=e + 0.5, edge=0.2, energies=[e], eta=0.03)
  print(pairs.norms, diabats.energies, fold.levels)
  ```

- Look at the norm first. It is what the Pauli principle leaves of the excitation, 1 for
  a molecule by itself; below 0.95 the flag `'molecular_pair_blocked'` is raised.
- The width needs a k-mesh fine enough for the broadening. The example has four k-points
  and shows the calls, not a converged width: it raises `'broadening_not_converged'`.
- The atoms of the molecule may be written in different images, as in coordinates that
  were wrapped into the cell. A molecule bonded to its own image is refused.
- Quasiparticle levels handed in as `energies` may differ between k and -k by the error of
  their continuation: the operator takes their mean. The diabats are refused beyond that.
- Without a gap no charge-transfer state is a diabat of its own. They stay among the
  pairs that are folded in.

**Not yet called by a driver.** The periodic full BSE and the vertex
self-energy built on it (`sigma_vertex_diag`), the symmetry-adapted ISDF
(`build_isdf_kpts_symm`),
`pbc_kpath` and the metal forms of `pbc_smallq` are complete, and their tests check
them, but no driver calls them yet. Both take partly filled levels:
each pair of levels m -> n enters the BSE with the root of (f_m - f_n)/2, and a
level m gives the self-energy a pole of weight f_m/2 below and one of weight
1 - f_m/2 above it.

**Metals.** Use Fermi smearing: the terms below need a temperature, and with
another smearing the code leaves them out and warns.
- Levels that are filled equally do not respond to a field that oscillates, but
  they do respond to a static one, with -df/de. This static Fermi-surface term is
  in the static screening of the BSE and in the G0W0 self-energy of both
  factorizations, `rpa_ecorr_thc(route='time')` included.
- In the static screened interaction, and only there, a level filled by less than 0.01
  electrons counts as empty, and one filled to within 0.01 as full, with a smooth
  passage (`pbc_occupations.screening_occupation`). A Fermi function has no end: a flat level
  of a molecule well above the Fermi level of a metal would otherwise screen its own charge. A
  constant density of levels keeps its response. It changes the numbers of every metal, those of
  the static screening of the BSE too. How much, for fcc aluminium (PBE, gth-szv, on meshes that are **not
  converged**, so this is the size of the change and says nothing about the accuracy):
  - One-shot G0W0 levels within 3 T of the Fermi level, relative to it, on 4x4x4: by up to 0.1, 0.3 and
    3.3 meV at a temperature T of 0.005, 0.01 and 0.02 Ha. Farther away by up to 16 meV, and on 3x3x3 by up
    to 37 meV. These are over interpolation points.
  - Over density-fitted integrals (`route='gdf'`) a level far from the Fermi level can move by more: by up to 0.4 eV
    on 3x3x3 at 0.01 Ha. On 5x1x1 at 0.02 Ha the lowest level, 21 eV below the Fermi level, moves by 0.2 eV, to -23.1 eV.
    Its equation has another solution at -45.6 eV, a satellite. Where such a solution can come in the place of the one
    taken, the flag `pbc_qp_second_root` names the level, see below.
  - The self-energy at the lowest Matsubara frequency, on 5x1x1 at 0.02 Ha: by up to 47 meV for a level and
    3.5 meV between bands. One-shot G0W0 and the first step of k-point scGW differ by this much: scGW makes its
    screening from the Green's function, which keeps the Fermi function.
- The self-energies hold the thermal population of the excitations.
- Still missing, with a warning: the static term in the vertex self-energy, and
  the q -> 0 term of the screened interaction (see above), which only a metal slab
  has (below). In a metal 1/eps is zero there, so **BSE energies and absolute levels of a metal are not converged
  numbers** on a single k-mesh.

**Levels relative to the Fermi level of a metal** (`pbc_quasiparticle_mu`)
- The quasiparticles have a Fermi level of their own. Measured from that of the
  mean field, the energies of `qp_energy_thc` and `qp_energy_g0w0` are off by some
  eV: 2 eV for aluminium on 4x4x4. `quasiparticle_levels` finds it and gives the
  levels relative to it:

  ```python
  import numpy as np
  from pyscf.pbc import dft, gto
  from pyscf.pbc.scf.addons import smearing_
  from src.SingleReference.Periodic.pbc_quasiparticle_mu import quasiparticle_levels

  cell = gto.M(a=2.025 * (np.ones((3, 3)) - np.eye(3)), atom='Al 0 0 0',
               basis='gth-szv', pseudo='gth-pbe')
  mf = dft.KRKS(cell, cell.make_kpts([3, 3, 3]), xc='pbe').density_fit()
  mf = smearing_(mf, sigma=0.02, method='fermi').run()
  got = quasiparticle_levels(mf, {0: [0, 1]}, alpha=12)      # levels 0 and 1 at the first k-point
  print(got.energies, got.weights)                           # E - mu (Ha) and pole strengths
  print(got.mu, got.shift, got.spread)
  ```

- All levels of G move by the shift of the Fermi surface, which is found from the
  electron number of the shifted quasiparticles. All levels are solved, so one that
  crosses the Fermi level, as a d level can, is counted where it ends. A constant in the self-energy,
  such as the largest part of the missing q -> 0 term, then drops out of E - mu.
- `spread` is how much the shift differs over the Fermi surface. A Fermi level
  not known to 0.05 eV is flagged.
- The equation of one level can have several solutions, and the one of largest pole strength Z up to 1 is
  returned. If none with Z above 0.5 is among them, one of Z between 1 and 2 is taken before a satellite: the continuation of a metal's
  self-energy can lift the Z of a quasiparticle above 1. `qp_energy_thc` does the same for a metal. For a system with a gap,
  unless `head=True`, and in the one-shot GWGammaInf the bound on Z stays 1. With a gap and smearing a Z above 1 can occur too, and is
  returned where the equation has no other solution.
- **A level returned with Z well above 1 comes from a poor continuation**, and the flag `z_outside` names it. For the lowest level of
  aluminium, Z = 1.7, interpolation points and density-fitted integrals differ by 0.6 eV.
- The flag `pbc_qp_second_root` names the levels where a small change can put another solution in the place of the one returned,
  and `second_roots` of the result holds the others (E - mu, Z). Common far from the Fermi level of a metal,
  where a level can then jump by many eV. On seeing it:
  - Do not use the energy of that level, and do not compare it between two geometries or meshes, before the choice is settled. Its
    `continuation` is no error bar for it.
  - Look at both solutions. One far from the level of the mean field with a small Z, beside one near it whose Z is close
    to 1 or just above, is a satellite.
  - Repeat with another `alpha`, or with the other route. A solution that stays is one of the self-energy, one
    that goes was made by the continuation. For a small cell `pbc_self_energy.qp_energy_g0w0` needs no continuation
    and lists all solutions.
- **Usable:** levels of a bulk metal within about 3 eV of mu, as far as the mesh
  itself is converged. **Not usable:** `mu` itself and work functions, and without
  `head=True` all levels of a metal slab: `mu` can be wrong by tens of eV there.

**A metal slab around q = 0** (`pbc_slab_metal`, `pbc_fermi_velocity`)
- Electrons at the Fermi surface screen a slowly varying charge completely at zero
  frequency and hardly at any other, with the change inside the Brillouin-zone cell
  around q = 0. The screened interaction there is therefore made at many momenta
  and averaged. `head=True` does this in `quasiparticle_levels` and in
  `quasiparticle_hamiltonian`, between the bands as well:

  ```python
  kernel = make_coulG_slab(cell, [6, 6, 1])                   # cell.dimension = 2, mf with Fermi smearing
  got = quasiparticle_levels(mf, {0: [0, 1]}, coulG_fn=kernel, head=True, alpha=24)
  print(got.screening.drude, got.screening.drude_levels)       # Drude weight, and that of this mesh
  ```

- It needs a functional without exact exchange. `route='gdf'` has it too, from
  density-fitted integrals: slower, and the way to check the interpolation points.
- The Bethe-Salpeter equation has the same average in its static W, over points and from
  integrals, for the same mean fields. Give it the levels that go with it, those of
  `quasiparticle_levels` with `head=True`:

  ```python
  w = static_interaction(mf, coulG_fn=kernel, head=True, alpha=24)
  bse = KPointBSE.from_points(w, energies=levels, spin='triplet')     # levels: (k-points, bands) in Ha
  ```

- `got.screening` says how the mesh does. `drude` is the Drude weight that a long wave
  finds, `drude_levels` that of the few levels which lie at the Fermi surface of this mesh; their
  response is scaled by the ratio. The further the two are apart, the coarser the
  mesh. **The real test is a second k-mesh:** no number from one mesh bounds the error.
- A mesh needs levels near the Fermi level. With few of them on a coarse mesh at a narrow
  smearing, the static screening does not fit that at the other frequencies, and every
  level goes wrong. The run warns, and stops where the misfit is large: take a
  finer mesh or a wider smearing. A slab whose gap is wide against the smearing is
  refused: its term is that of an insulator (above).
- A level that does not move with k and lies at the Fermi level is flagged. That can be
  a level of a molecule, and how much of it screens at zero frequency depends on the smearing.

**The quasiparticle Hamiltonian between the bands** (`pbc_qp_hamiltonian`)
- `quasiparticle_hamiltonian` gives a static Hermitian matrix H(k) between all bands,
  for a metal and for a system with a gap. It is mode B of Kotani, van Schilfgaarde
  and Faleev (Phys. Rev. B 76, 165106 (2007)): each level has its own quasiparticle
  energy on the diagonal, and between bands Sigma_c is taken at the Fermi level. A
  level of a molecule mixes with the bands of a surface only through these elements.
  With `mf` of the example above:

  ```python
  from src.SingleReference.Periodic.pbc_qp_hamiltonian import quasiparticle_hamiltonian

  h = quasiparticle_hamiltonian(mf, alpha=12)
  print(np.linalg.eigvalsh(h.matrix[0]))     # E - mu (Ha) at the first k-point, bands mixed
  ao = h.in_ao()                             # <mu|H - mu|nu> in the atomic orbitals, to project on fragments
  ```

- A mean field without smearing has to have a gap. There `head=True` adds the q -> 0
  term, with `exxdiv='ewald'` for a crystal and `coulG_fn=make_coulG_slab(cell, kmesh)`
  for a slab. The term is on the diagonal alone. The Fermi level is the middle of the
  gap; for diamond on 3x1x1 another place in the gap moves the elements between bands by
  up to 24 meV and the eigenvalues within 15 eV of the gap by 1 meV.
- All of it comes from one build of the self-energy.
- `spread` says how well each eigenvalue is known with respect to the step to the
  Fermi level. `at_own_energy` estimates what each element between bands would change by
  if it were taken at the energy of its two levels: the error of mode B for a level far
  from the Fermi level that is a strong mixture, such as that of an adsorbate in a band.

**Band structures** (`pbc_kpath`)
- Interpolates the quasiparticle correction QP(k) - eps(k), which is smooth
  even where the bands themselves are not, then adds it to a mean-field band
  structure evaluated directly on the path.
- Uses plain Fourier interpolation over the k-mesh, not Shankland-Koelling-
  Wood: SKW's star functions need the full space group, and the mesh
  generally has fewer symmetries than the lattice.

**Key references**
- Sander, Maggio and Kresse, Phys. Rev. B 92, 045209 — complex-Hermitian
  Casida equations for extended systems.
- Yeh and Morales, J. Chem. Theory Comput. 2024, 20, 3184 — k-point ISDF/THC
  for RPA and GW, including the symmetry-adapted (IBZ) reduction (Sec. 4).
- Zhu, Yeh, Morales et al., J. Chem. Theory Comput. 2026, 22, 2904 — grid
  admissibility for periodic ISDF on pseudized vs. all-electron bases.
- Förster et al., J. Chem. Theory Comput. 2025, 21, 9347 — AUTO Fermi-Dirac
  Coulomb damping for periodic RI-RPA/RI-V.
- Stern, Phys. Rev. Lett. 18, 546 (1967) — the 2D electron gas static
  polarizability behind the slab small-q head.
- Guandalini and Sesti — mini-Brillouin-zone averaging of the screened
  interaction near q = 0.
- Duchemin, Jacquemin and Blase, J. Chem. Phys. 144, 164106 (2016) — the
  v → v + ṽ dielectric-embedding scheme, here specialized to a slab cavity.
- Shinaoka, Otsuki, Ohzeki and Yoshimi, Phys. Rev. B 96, 035147 (2017); Li,
  Wallerberger, Chikano, Yeh, Gull and Shinaoka, Phys. Rev. B 101, 035144
  (2020) — the intermediate-representation basis and sparse Matsubara
  sampling used for finite-temperature (metallic) GW.
