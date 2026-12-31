# Crystals: RPA, GW and BSE with k-points

The periodic code in `src/SingleReference/Periodic` computes band energies,
excitations and correlation energies of crystals, metals, surfaces and layers. It starts
from a converged closed-shell Hartree-Fock or Kohn-Sham calculation of pyscf with
k-points and density fitting (`KRHF` or `KRKS`).

This page covers what is common to all systems, and crystals with a gap. Two more pages
build on it:

- [Metals, slabs and molecules on surfaces](periodic-metals-and-slabs.md)
- [Self-consistent GW and vertex corrections for crystals](periodic-scgw.md)

## Which function for which question

| question | function | module |
|---|---|---|
| a few levels of an insulator at one k-point | `qp_energy_thc(cell, mf, kn=0, alpha=15, head=True, exxdiv='ewald')` | `pbc_isdf_gw` |
| excitons at zero momentum | `static_interaction` and `KPointBSE` | `pbc_bse_action`, `pbc_bse_operator` |
| RPA correlation energy | `rpa_ecorr_thc(cell, mf, alpha=15)[0]` | `pbc_isdf_rpa` |
| levels of a metal relative to its Fermi level | `quasiparticle_levels(mf, states)` | `pbc_quasiparticle_mu` |
| all bands at all k-points, and their mixing, H(k) | `quasiparticle_hamiltonian(mf)`; for an insulator with `head=True, exxdiv='ewald'` | `pbc_qp_hamiltonian` |
| results that do not depend on the starting mean field | `scgw_k(mf, head=True)` | `pbc_scgw` |
| the same with electron-hole attraction in the self-energy | `scgw_k(mf, head=True, vertex=True)` | `pbc_scgw` |
| an excitation of a molecule on a metal | `metal_diabats`, `spectral_fold` | `src.fragments` |
| a band structure along a path | see [Band structures](#band-structures) | `pbc_kpath` |

## A first calculation

`examples/34_crystal_gw_bse.py` computes the gap, the lowest excitons and the RPA energy
of diamond. The heart of it:

```python
from pyscf.pbc import dft, gto

from src.SingleReference.Periodic.pbc_isdf_gw import qp_energy_thc

a = 1.7834                                       # half of the cubic lattice constant
cell = gto.M(a=[[0, a, a], [a, 0, a], [a, a, 0]],
             atom=[('C', (0, 0, 0)), ('C', (a / 2, a / 2, a / 2))],
             basis='gth-szv', pseudo='gth-pade', verbose=0)
mf = dft.KRKS(cell, cell.make_kpts([2, 2, 2]), xc='pbe').density_fit().run()
levels = qp_energy_thc(cell, mf, kn=0, states=[3, 4], alpha=15,
                       exxdiv='ewald', head=True)
print('gap at the first k-point: %.3f eV' % ((levels[1] - levels[0]) * 27.2114))
```

```text
gap at the first k-point: 13.083 eV
```

`kn` is the index of the k-point, `states` the bands (by default the highest filled and
the lowest empty one) and `alpha` the number of interpolation points per orbital.
Energies are in Hartree. Each call builds the self-energy again; for all k-points use
`quasiparticle_hamiltonian`, as the example does, which needs one build. The full example
takes a few minutes and prints

```text
smallest gap on the mesh, PBE             6.354 eV
smallest gap, G0W0 without the term       8.182 eV
smallest gap, G0W0 with    the term      13.082 eV
lowest singlet excitation, BSE@G0W0     7.220 eV
lowest triplet excitation, BSE@G0W0     6.477 eV
RPA correlation energy                 -0.16997 Ha per cell
```

The term at zero momentum moves this gap by 5 eV, because the mesh is so coarse. A 2x2x2
mesh and a minimal basis are far from converged, so none of these numbers should be
compared with an experiment.

Three settings decide whether a number can be trusted:

1. **the k-mesh**, with `head=True` (see [below](#what-a-finite-k-mesh-misses));
2. **the orbital basis**, always one with pseudopotentials (`gth-*`) for the
   interpolation route;
3. **the interpolation points**, `alpha`.

## Two factorizations

Both express the Coulomb interaction between pairs of orbitals by small arrays.

- **Interpolation points (ISDF or THC)**, after Yeh and Morales, J. Chem. Theory
  Comput. 20, 3184 (2024): the cost grows linearly with the number of k-points. This is
  the route to use: `qp_energy_thc`, `rpa_ecorr_thc`, `static_interaction` (`pbc_isdf`,
  `pbc_isdf_rpa`, `pbc_isdf_gw`).
- **Gaussian density fitting (GDF)**: explicit three-centre integrals for every
  momentum transfer (`pbc_integrals`, `pbc_casida`, `pbc_rpa`, `pbc_self_energy`). It is
  the reference, checked against pyscf's `krgw_ac` and by folding supercells. The
  memory grows with the square of the number of k-points, so it serves modest meshes.

At a temperature, `rpa_ecorr_thc(route='time')` returns the correlation part of the
grand potential as a Matsubara sum, for gaps and smeared metals alike.
`route='frequency'` is the integral at zero temperature. It is incomplete on a smeared
metal, where it lacks the static Fermi-surface term.

## The k-mesh

The k-mesh may start at any point: `cell.make_kpts(..., with_gamma_point=False)`
works on every RPA route. The RPA routes and `qp_energy_thc` refuse a mesh that
lacks -k for some k (`scaled_center`), and those that run in imaginary time
refuse k-points in another order than that of `make_kpts`.

## Orbitals that a k-point does not have

In a nearly linearly dependent basis pyscf drops combinations of the basis
functions. The one-shot routes then work with the orbitals that are left and say
how many are missing, so `x` of `get_exchange_minus_vxc` and the levels of the
integrals have fewer columns than `mf.mo_energy`.

Often a k-point keeps fewer orbitals than another, above all in a metal. RPA,
G0W0, BSE, the Fermi level and the quasiparticle Hamiltonian take that. Arrays with one entry per level are then
as long as the largest number, and hold NaN where a k-point has no orbital. With the
`cell` and `mf` of the first calculation:

```python
import numpy as np

from src.SingleReference.Periodic.pbc_integrals import PBCDFIntegrals

d = PBCDFIntegrals.from_scf(cell, mf)
print(d.norb)                          # orbitals at each k-point; [27, 28, 28], for example
print(np.isnan(d.mo_energy).sum())     # how many places have none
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

## What a finite k-mesh misses

At zero momentum transfer the Coulomb interaction diverges, and a k-mesh leaves this
point out. The error falls very slowly with the mesh. `head=True` corrects it; use it for
insulators.

- The one-shot routes (`qp_energy_thc`, `qp_energy_g0w0`, the BSE) have by
  default no q -> 0 term in the screened interaction, and with `exxdiv=None` none
  in the exchange. In three dimensions the error falls only as N_k^(-1/3). It is set by
  the Madelung constant xi of the k-mesh (3.0 eV for silicon on 4x4x4) and the
  dielectric constant eps; the warning gives xi for your mesh.
- `head=True` adds the term in all of them, for a three-dimensional insulator on a
  mesh of more than one k-point:

  ```python
  from pyscf.pbc import scf

  from src.SingleReference.Periodic.pbc_self_energy import (get_exchange_minus_vxc,
                                                            qp_energy_g0w0,
                                                            solve_rpa_all_q)

  kpts = cell.make_kpts([2, 2, 2])
  mf = scf.KRHF(cell, kpts).density_fit().run()          # exxdiv='ewald', pyscf's default
  levels = qp_energy_thc(cell, mf, alpha=15, exxdiv='ewald', head=True)

  d = PBCDFIntegrals.from_scf(cell, mf)                  # the density-fitted route
  x = get_exchange_minus_vxc(mf, exxdiv='ewald')
  level = qp_energy_g0w0(d, solve_rpa_all_q(d), 0, 3, exchange_minus_vxc=x[0, 3], head=True)
  print(levels[0], level['qp'])           # the highest filled level at the first k-point, Ha
  ```

  The exchange has to hold the Madelung constant that the term screens, so it is
  refused without `exxdiv='ewald'`, and so is a Hartree-Fock or hybrid mean field
  made without it: its gap is too small already. A metal is refused as well, and so
  is a mesh too coarse to extrapolate the inverse dielectric constant to q -> 0,
  where the fit gives a value outside (0, 1); the value is returned as
  `eps_inverse`. What the mesh still misses falls as 1/N_k. For a slab see
  [Slabs](periodic-metals-and-slabs.md#slabs).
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

## The Bethe-Salpeter equation at zero total momentum

The operator is `KPointBSE` (`pbc_bse_operator`), which `pbc_bse_action` applies to
vectors.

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
               atom='H 0 0 0.2; H 0.2 0 0.9; He 2.0 0.1 0; He 2.1 0 1.5', verbose=0)
  mf = scf.KRHF(cell, cell.make_kpts([1, 1, 3]), exxdiv=None).density_fit().run()
  pairs = KPointPairs.from_mf(mf, [[0, 1], [2, 3]], floor=0.3)   # H2 and the He chain

  w = static_interaction(mf, alpha=12)                 # 12 points per orbital
  k = KPointBSE.from_points(w, pairs, spin='triplet')
  lowest = FragmentPartition.build(k, pairs, sites={0: 1}).a_eff   # the exciton of H2, Ha
  print(lowest)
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

## Interpolation points in detail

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

## Integrals of the density-fitted route

- `PBCDFIntegrals.from_scf` reads the k-point GDF 3-center integrals the same
  way `krgw_ac` does, then repacks them by momentum transfer `q`:
  `L[q][ki]` holds the factor for the pair `(ki, ki+q)`.
- It reads three-dimensional cells only. The Coulomb metric of pyscf's truncated
  2D kernel has a negative part, which `L` cannot carry: such a cell is refused,
  and a slab takes a damped kernel ([Slabs](periodic-metals-and-slabs.md#slabs)).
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
  a damped or screened kernel ([Slabs](periodic-metals-and-slabs.md#slabs)) swap in with no other change.

## RPA and Casida equations on the density-fitted route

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

## The self-energy on the density-fitted route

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

## Band structures

`pbc_kpath`:

- Interpolates the quasiparticle correction QP(k) - eps(k), which is smooth
  even where the bands themselves are not, then adds it to a mean-field band
  structure evaluated directly on the path.
- Uses plain Fourier interpolation over the k-mesh, not Shankland-Koelling-
  Wood: SKW's star functions need the full space group, and the mesh
  generally has fewer symmetries than the lattice.

## Pieces without a driver

The periodic full BSE and the vertex
self-energy built on it (`sigma_vertex_diag`), the symmetry-adapted ISDF
(`build_isdf_kpts_symm`),
`pbc_kpath` and the metal forms of `pbc_smallq` are complete, and their tests check
them, but no driver calls them yet. Both take partly filled levels:
each pair of levels m -> n enters the BSE with the root of (f_m - f_n)/2, and a
level m gives the self-energy a pole of weight f_m/2 below and one of weight
1 - f_m/2 above it.

## References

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
