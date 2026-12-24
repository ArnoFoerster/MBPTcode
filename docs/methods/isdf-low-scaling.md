# Low-scaling factorization

**Low-scaling factorization** — interpolative separable density fitting
(ISDF) on optimized atomic interpolation grids. It backs the space-time GW
route, `solve_bse_isdf` (a BSE on the same factors), and ISDF-J/K for the
SCF, which replaces the density-fitted `cderi` and so removes the
three-index tensor from the memory budget.

A grid level (`Numerics(isdf={'level': 'G3'})`) names the fit described under
"Augmented basis sets" below: least-squares tensor hypercontraction on points
pivoted from the level's grid, by default
max(0.16 x the candidate points, 400 x the atoms), or `pivot_points` of them.
The 400 a atom is an input, `pivot_points_per_atom` (`--pivot-points-per-atom`
and, for the ISDF-K mean field, `--scf-pivot-points-per-atom`): 200 halves
the points, a cheaper fit with pivot-tie noise of a few meV, with
the same fraction term, level floors and growth; `pivot_points` is a total
count and takes none of them, so the two are refused together.
The count can also be chosen by a threshold in place of a count:
`pivot_threshold` (`--pivot-threshold`) stops the pivoted Cholesky where the
largest residual diagonal falls below that fraction of the largest diagonal of
the AO-product Gram matrix, and the points it kept are the count.
Give the threshold or a count (`pivot_points` or `pivot_points_per_atom`),
never both; a smaller threshold keeps more points, and the first points of
a threshold run are those of a count run of that size. Factors on a threshold
therefore reuse the pivoting of the ISDF-K mean field converged just before
them, if it stands on the same level's candidate points (its `ao_products`
fit) and its count reached the threshold; otherwise, and for a linear
molecule, they pivot themselves, to the same points. A walk decides the
count at its first geometry and at each refreeze and keeps it in between. The
orbital check and the growth of the count apply as for a count; the levels'
floors do not.

```python
numerics = Numerics(isdf={'level': 'G3', 'pivot_threshold': 1e-3})
```

The ISDF-K mean field's own fit is the `--scf-grid` level's tabulated
Duchemin-Blase grid unless `--scf-isdf-test-set ao_products` is given, and a
`--scf-pivot-points` or `--scf-pivot-points-per-atom` given alone switches it
to the pivoted `ao_products` fit: the energies are those of another fit, not
the default's. The run's header line names the fit that ran, and the ground
state's record holds it (`scf_fit`) beside the stage records' `factor_layout`
(`scf_test_set`).
There is no default level: a calculation names one. The separable RI of
Duchemin and Blase
([J. Chem. Phys. 150, 174120 (2019)](https://doi.org/10.1063/1.5090605)) on
the tabulated grid is reached by naming it,
`Numerics(isdf={'level': 'G3', 'test_set': 'duchemin_blase'})`.

## Augmented basis sets

The published fit is trained on each AO times the AOs up to d, plus the
auxiliary functions. On an augmented basis it misses the densities of the
near-null AO combinations the diffuse functions bring, and a BSE on such
factors finds a spurious low root: for CBP in aug-cc-pVDZ (LRC-wPBEh, every
AO combination kept) the lowest singlet comes out 2.6 eV below the
density-fitted reference, and adding grid points does not help.

The remedy is least-squares tensor hypercontraction (LS-THC) of Parrish,
Hohenstein, Martinez and Sherrill
([J. Chem. Phys. 137, 224106 (2012)](https://doi.org/10.1063/1.4768233)),
used as the ISDF fit: it is trained on every AO product with the residual
measured in the Coulomb metric (`test_set='ao_products'`), each point's row
scaled to unit length, on points chosen with Matthews' pivoted Cholesky
selection
([J. Chem. Theory Comput. 16, 1382 (2020)](https://doi.org/10.1021/acs.jctc.9b01205)):
`pivot_points` points from the atomic grid of the level with every radial
shell doubled, those whose AO products the points already taken represent
worst. On CBP and PXZ-TRZ in
aug-cc-pVDZ, 9000 to 10000 such points put the lowest three singlets and
triplets within 0.6 meV of the density-fitted reference, with 2.5 to 3 times
fewer points than the G3 grid and 6 to 10 times faster.

```python
from pyscf import gto, scf
from src.Base.numerics.numerics import Numerics
from src.SingleReference.BSE.solve import solve_bse_isdf

mol = gto.M(atom='O 0 0 0.117; H 0 0.757 -0.468; H 0 -0.757 -0.468',
            basis='aug-cc-pvdz')
mf = scf.RHF(mol).density_fit(auxbasis='aug-cc-pvdz-ri').run()
numerics = Numerics(isdf={'level': 'G3', 'pivot_points': 800})
omega, X, Y, info = solve_bse_isdf(mf, mol, mol.nelectron // 2, qp=None,
                                   numerics=numerics)
```

The cheaper 200 a atom is one field away:

```python
numerics = Numerics(isdf={'level': 'G3', 'pivot_points_per_atom': 200})
```

The same `Numerics` serves the gradient chains: the points are chosen once,
at the reference geometry, and then move with their atoms, so the energy is
a smooth function of the geometry and the forces are its derivative. Under
MPI the points are divided over the processes in fixed blocks: the selection
keeps only its factor columns (about 16 GB over all processes for 20000 of
100000 candidate points) and never the candidates' whole Gram matrix, and
picks the same points on any number of processes; the fit and its force
divide the three-centre integrals over the processes, and change with their
number only in the last digits. On the row-distributed fit
(`fit='rows'`) the fit and its force run in fixed blocks of points over the
processes, so no process holds a points-by-points array, and give the same
digits on any number of processes.

The ISDF-K mean field keeps the separable RI on its tabulated grid unless
`test_set='ao_products'` is named: those points follow the atoms, so its
energy is smooth along a walk. Pivoted points are smooth only inside a frozen
selection, and a mean field built outside a gradient chain pivots again at
every geometry: on formaldehyde (cc-pVDZ, the walks' ISDF-K grid) the
curvature along one coordinate came out 1.007 Ha/Bohr^2 from the forces
against 5.784 from the energies, where the tabulated grid's two agree. Named, it takes the same two settings from the same `Numerics`
(its parent is the grid of `numerics.scf.grid_level`): its exchange is built
on the AO-product fit, and where its parent and point count are those of the
post-SCF factors, the two share one selection and one fit. On formaldehyde in
aug-cc-pVDZ (LRC-wPBEh, 900 points) its orbital energies stay within 0.8 meV
of the density-fitted mean field, the dipole within 4e-4 D and the force
within 1e-4 Ha/Bohr; its total energy carries a bias of up to a few mHa on
large molecules, which excitation energies do not see.

## What the fit does

ISDF writes the product of two orbitals on a set of interpolation points r_P:

    phi_p(r) phi_q(r) ~ sum_P phi_p(r_P) phi_q(r_P) zeta_P(r)

so a four-index integral becomes (pq|rs) ~ sum_PQ X_P^pq M_PQ X_Q^rs, with
X_P^pq = phi_p(r_P) phi_q(r_P) and M the Coulomb matrix of the fitting
functions. The orbital products separate, which is what lets the GW
self-energy be a pointwise product in imaginary time (cubic cost) and the BSE
action a pair of small contractions. The same factors serve the SCF (ISDF-J/K),
GW, BSE and the gradient, and a calculation reuses one fit throughout: a second
fit comes back in another gauge, and mixing gauges gives a wrong answer that
still converges.

## Settings (`Numerics(isdf=...)`)

| field | default | meaning |
|---|---|---|
| `level` | none (required) | accuracy level of the interpolation grid: `'G1'`, `'G2'`, `'G3'` or `'GH'` |
| `test_set` | `'ao_products'` wherever a grid is named | what the fit is trained on: `'ao_products'` (every AO product in the Coulomb metric) or `'duchemin_blase'` (the separable RI on its tabulated grid) |
| `pivot_points`, `pivot_points_per_atom`, `pivot_threshold` | 400 points per atom, floors per level | the number of points of the `'ao_products'` fit; give one of the three |
| `fit` | `None` (replicated) | `'rows'` divides the fit over MPI ranks in fixed blocks |
| `l_max_second` | 2 | highest angular momentum of the second AO in the training co-densities (`duchemin_blase`) |
| `pair_tol` | 1e-6 | pair screening of the fit |
| `regularization` | 4e-7 | Tikhonov epsilon of the fit |
| `basis`, `auxbasis` | the mean field's, its `-ri` partner | the basis the grid is fitted in and its auxiliary set |
| `runtime_radii` | `False` | `True` lets a grid with no tabulated row be optimized at run time; otherwise it is refused |
| `subspace` | see [GW](gw.md) | the grid subspace of the space-time BSE |

The levels are tabulated per basis: `'G1'`, `'G2'` and `'G3'` for cc-pVDZ,
cc-pVTZ, cc-pVQZ, aug-cc-pVDZ, aug-cc-pVTZ and def2-TZVPP, and `'GH'` for
cc-pVDZ, cc-pVTZ and aug-cc-pVTZ. Against `solve_bse_df`, the three lowest BSE roots
agree within 8 meV at `'G1'`, 4 meV at `'G2'` and 2 meV at `'G3'`. Each
element of the molecule needs a row in the shipped radii table at that basis
and level: a grid the table lacks is refused (`UntabulatedISDFGrid`) unless
`runtime_radii=True` declares that it is optimized at run time, because that
is another grid, which no validation describes.

The mean field has its own settings in `Numerics(scf=...)`: `route`
(`'df'`, `'isdf'` or `'exact'`), `auxbasis`, `grid_level`, and for the ISDF-K
fit `test_set` and `pivot_points`. `xc_grid` is the pyscf grid level of a
Kohn-Sham functional, 4 by default.

## A runnable example

`examples/09_isdf_gw_space_time.py` runs an ISDF mean field, then the space-time
GW and the BSE on the same factors for water. `examples/24_gw_bse_many_nodes.py`
runs a larger molecule the way a cluster job does.
