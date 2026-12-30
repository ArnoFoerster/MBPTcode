# Self-consistent GW and vertex corrections for crystals

One-shot GW depends on the mean field it starts from. The methods on this page reduce or
remove that dependence, at a much higher cost than `qp_energy_thc`
([Crystals](periodic.md)).

| method | function | what it does |
|---|---|---|
| self-consistent GW | `scgw_k(mf)` | iterates the full Green's function until it no longer changes |
| self-consistent GW with a vertex | `scgw_k(mf, vertex=True)` | adds the electron-hole attraction (GWGammaInf) to the self-energy |
| one-shot GWGammaInf | `KPointDlinGWGammaInf(mf)` | the vertex once, on the mean field's orbitals; can be repeated by hand |

## Self-consistent GW

The Green's function G gives the polarizability P = G G, this the screened interaction
W = v + v P W, and this the self-energy Sigma = -G W, from which the Dyson equation
returns a new G. The loop runs on the imaginary axis at a finite temperature until G is
stationary. The modules are `pbc_scgw`, `pbc_scgw_sigma`, `pbc_scgw_vertex` and
`pbc_head_limit`.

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
             basis='gth-szv', pseudo='gth-pade', verbose=0)
mf = scf.KRHF(cell, cell.make_kpts([2, 2, 2])).density_fit().run()
res = scgw_k(mf, head=True)
print(res.energy, res.band_gap())       # Ha per cell; (gap, direct gap), Ha
```

```text
-7.592826234866189 (0.2646139639277596, 0.2904333512782653)
```

`examples/37_periodic_scgw.py` runs a chain of hydrogen molecules with and without the
vertex:

```text
Hartree-Fock              E = -1.134104 Ha per cell
scGW                      E = -1.179977 Ha per cell   gap 20.948 eV   converged: True
scGW + GWGammaInf vertex  E = -1.167436 Ha per cell   gap 20.850 eV   converged: True
```

The result `res` holds, among others, `energy` (Hartree per cell), `mu`, the density
matrix `dm`, `converged`, `history` (one entry per cycle) and `numerical_flags`. Look at
`converged` before you use a number.

## One-shot GWGammaInf

The modules are `pbc_dlin`, `pbc_head`, `pbc_riccati` and `pbc_exchange_grid`.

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
