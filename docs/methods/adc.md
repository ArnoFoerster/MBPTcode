# ADC

**ADC** — the algebraic-diagrammatic construction of Schirmer, Cederbaum and
Walter, [Phys. Rev. A 28, 1237 (1983)](https://doi.org/10.1103/PhysRevA.28.1237),
for ionization potentials and electron affinities (Dyson IP/EA-ADC) and for
neutral excitation energies (EE-ADC).

## Ionization potentials and electron affinities

`ADCSolver(mf, level=...)` picks the branch from the reference: spin-adapted
for RHF, spin-orbital for UHF.

| branch | hand-written levels | generated levels (`pdaggerq=True`) |
|---|---|---|
| RHF, spin-adapted (CSF basis) | ADC(2)-X, ADC(3), Faddeev-ADC(3) | ADC(2), ADC(3), ADC(4), ADC(4) without triples (`adc4t2`), ADC(5) |
| UHF / spin-orbital | ADC(3), Faddeev-ADC(3) (dense reference) | ADC(2), ADC(2)-X, ADC(3), ADC(4) |

The hand-written levels have dense and matrix-free (Davidson) routes, density
fitting, Epstein-Nesbet denominator dressing, and static self-energy
corrections; see `examples/` 01 to 08.

The generated levels run on modules the code generators write on your own
machine (see [Installation](../installation.md)). From ADC(4) on, the
hierarchy can be built in more than one way, and the results differ, so
`construction=` is required there and a call without it is refused:

| `construction=` | what it builds |
|---|---|
| `'twosector'` | the intermediate-state supermatrix of two excitation classes; incomplete from ADC(4) on |
| `'union'` | the complete form, on the union of the excitation spaces |
| `'diagrammatic'` | the complete form, assembled diagram by diagram |

Below ADC(4) the three coincide, and leaving `construction` out gives the
two-sector operator.

### Faddeev-ADC(4)

Faddeev-ADC(4) is the Faddeev-ADC(3) pencil with the second-order parquet
kernel: a static second-order dressing of every line, and the couplings to the
3h2p/3p2h space taken from diagrammatic ADC(4). Its self-energy agrees with
diagrammatic ADC(4) through fourth order (`tests/test_faddeev_adc4.py` and
`tests/test_faddeev_adc4_restricted.py` hold the difference to fifth order).
It is not an `ADCSolver` level; it has two entry points:

- `adc_u_faddeev4.build_supermatrix(s, nocc, ...)`: the dense spin-orbital
  supermatrix, on a solver with dense integrals;
- `adc_r_faddeev4.FaddeevADC4Operator(s, gen, nocc, ...)`: restricted and
  matrix-free, density-fitted or dense, with the 3h2p/3p2h space folded
  exactly; `gen` is the generated restricted ADC(4) operator on the same
  orbitals, so this route needs the generated modules.

## Excitation energies

`solve_ee_adc(mf, level=..., nroots=..., spin=..., numerics=...)` (from
`src.SingleReference.ADC.eeADC.solve`) gives the lowest neutral excitations
at ADC(2) or ADC(3), singlets and triplets separately, dense or matrix-free,
with density fitting (`df=True`):

```python
from pyscf import gto, scf

from src.Base.numerics.numerics import Numerics
from src.SingleReference.ADC.eeADC.solve import solve_ee_adc

mol = gto.M(atom='O 0 0 0.117; H 0 0.757 -0.469; H 0 -0.757 -0.469',
            basis='cc-pvdz', verbose=0)
mf = scf.RHF(mol).density_fit(auxbasis='cc-pvdz-ri').run()

result = solve_ee_adc(mf, level='adc2', df=True, nroots=3, spin='singlet',
                      numerics=Numerics())
e, Z = result
print(e * 27.2114, 'eV')            # the three lowest singlets
print(result.converged)             # one flag per root
```

For large molecules, `fold=True` solves ADC(2) on the singles space only,
with the doubles folded in at each root's own frequency, on density-fitted
tiles that bound the memory (`tile_gb`) and split over MPI ranks.
`spin_scaling=` applies spin-component scaling (SCS, SOS or any pair of
factors) to the doubles. `environment=` places the molecule in a solvent
continuum, and on the folded route `state_specific='vertical'` or
`'equilibrium'` adds the state-specific response of the solvent to the
orbital-relaxed density of each root (`ss_density='relaxed'`, the default, as
in the classical state-specific energy; `'unrelaxed'` takes the ISR density). See
`examples/19_ee_adc.py` and `examples/21_ee_fold.py`.

**Spin-orbit couplings and transition dipoles.** The folded roots of one
geometry, singlets and Ms = 0 triplets, and the ADC(2) one-particle
transition densities between them (ground to excited, singlet to triplet,
triplet to triplet) come from `gradients.adc.ee_spectrum.adc2_spectrum`. The
densities are built one occupied tile at a time and split over MPI ranks, so
they run at the size the fold does. `properties.transition_moments
.spectrum_properties` turns them into the spin-orbit table (the operator the
numerics declare, RI-SOMF with X2C by default), the transition dipoles and the oscillator strengths, and
`photophysics.minimum.from_adc2_spectrum` hands them to the rate layer.
SCS-ADC(2) (`MP2State` with `spin_scaling='scs'`) gives energies and
geometries only: spin-component scaling breaks spin-rotation symmetry, so
SCS spin-orbit couplings are not well defined, and the rate layer refuses
them and takes ADC(2)'s.

```python
from pyscf import gto, scf

from src.Base.numerics.numerics import Numerics
from src.gradients.adc.ee_spectrum import adc2_spectrum
from src.gradients.state_models import HFState, MP2State
from src.properties.transition_moments import spectrum_properties


def make_scf(mol):
    mf = scf.RHF(mol).density_fit(auxbasis='cc-pvdz-jkfit')
    mf.conv_tol, mf.conv_tol_grad = 1e-10, 1e-9
    return mf


mol = gto.M(atom='C 0 0 0; O 0 0 1.205; H 0 0.94 -0.587; H 0 -0.94 -0.587',
            basis='cc-pvdz', verbose=0)
spec = adc2_spectrum(MP2State(HFState(mol, make_scf), frozen=2,
                              auxbasis='cc-pvdz-ri', numerics=Numerics()), 3)
props = spectrum_properties(spec, 3, numerics=Numerics())
print(props['socme'] * 219474.63, 'cm-1')   # rows S0, S1, S2, S3; columns T1-T3
```

Spin-component scaling is not invariant under spin rotations, so the three
sublevels of an SCS-ADC(2) triplet are not degenerate.
`SingleReference.ADC.eeADC.ee_ri_flip.RIFoldSpinFlip` solves the Ms = +-1
components on the same fold, which measures the splitting (tenths of an eV
for the T1 of an organic emitter); that is why the rate layer takes no
SCS-ADC(2) spin-orbit couplings.

ADC(2) has analytic nuclear forces on the folded, density-fitted route; they
drive the gas-phase and solvated ADC(2) geometry optimizations of `python -m
src.photophysics solvated` ([Gradients](gradients.md),
[Environments](environments.md)).

**Vertical excitation energies from the command line** — the ADC(2)
singlets and triplets of one molecule, in the gas phase or in a continuum,
on the folded, density-fitted route, written as one JSON record. Run it from
the repository root (or with the root on `PYTHONPATH`):

```bash
python -m src.SingleReference.ADC.eeADC --xyz water.xyz --basis cc-pvdz \
    --auxbasis cc-pvdz-ri --jk-auxbasis cc-pvdz-jkfit --nroots 3 \
    --out-dir water_adc2
```

`water_adc2/record.json` holds the SCF, each spin channel's energies and
convergence flags, and the singlet-triplet gap. A rerun reuses the SCF density
(`scf.npz`) and every finished channel (`channel_<spin>.json`). `--environment
toluene` puts the molecule in a continuum, and `--estimate-only` prints the
memory a run would need. `--help` lists every option.

**On a GPU** — `--device gpu` (or `numerics.layout.device='gpu'`; CuPy and a
GPU are required, and a missing one is refused before any work) puts the
folded ADC(2) operator on the device: the MP1 amplitude pass and the Laplace
fold-diagonal sums, every product of the operator with the factors resident on
the device, the orbital-response kernel of the Z-vector equations, and the
occupied tiles of the excited-state relaxed density. Each result comes back to
the host once. The same option drives a geometry optimization,
`python -m src.photophysics solvated --method adc2 --device gpu`; the whole run
stays on the device. The sums that feed a result are taken in a fixed order,
so one device gives the same bits at every rank count. An operator whose
factors and one tile's working set do not fit the free device memory is
refused. See [Parallel runs](../parallel.md).

## Options of the two solvers

### Ionization potentials and electron affinities

`ADCSolver(mf, mol=None, level='adc3', df=False, matrix_free=True,
en_dress=None, pdaggerq=False, construction=None)`:

| argument | meaning |
|---|---|
| `level` | one of `'adc2'`, `'adc2x'`, `'adc3'`, `'adc4'`, `'faddeev_adc3'`; the table above says which exist for which reference and with which `pdaggerq` setting |
| `df` | density-fitted integrals (hand-written levels only; the generated spin-orbital branch has none) |
| `matrix_free` | Davidson on the matrix-vector product; `False` builds the supermatrix and returns every pole |
| `en_dress` | Epstein-Nesbet dressing of the doubles denominators (`True` is the hole-hole plus particle-particle dressing) |
| `pdaggerq` | the generated blocks; they need the code-generated modules ([Installation](../installation.md)) |
| `construction` | required at `'adc4'`: `'twosector'`, `'union'` or `'diagrammatic'` |

`solver.solve(static_correction=None, nroots=1, homo_index=None, ref_vec=None,
tol=None, method='davidson', omega_range=None, max_cycle=200)` returns
`(e, Z)`: the Green's-function poles `e` (Hartree, negative for removal
energies, so the ionization potential is `-e`) and their pole strengths
`Z`. A matrix-free solve seeds the Davidson on the HOMO (`homo_index`) or on
`ref_vec`, follows that root, and returns `nroots` of them; a dense solve
returns every pole. An unconverged root warns and sets
`solver.last_result['conv']` to `False`. `method='lanczos'` with an
`omega_range` gives a continued-fraction spectral solve of the poles in that
window. The static self-energy beyond third order is
`build_static_correction(mf, kind='mp2_relaxed', numerics=...)`.

```python
from pyscf import gto, scf

from src.Base.numerics.constants import HARTREE_TO_EV
from src.SingleReference.ADC import ADCSolver

mol = gto.M(atom='O 0 0 0.117; H 0 0.757 -0.469; H 0 -0.757 -0.469',
            basis='cc-pvdz', verbose=0)
mf = scf.RHF(mol).run()
e, Z = ADCSolver(mf, level='adc3').solve(nroots=2)
print(-e * HARTREE_TO_EV, Z)       # the lowest two ionization potentials, eV
```

### Excitation energies

`solve_ee_adc(mf, mol=None, level='adc3', nroots=5, route='spinfree', df=False,
spin=None, matrix_free=True, en_dress=None, frozen=0, auxbasis=None,
fold=False, environment=None, numerics=..., state_specific='off',
ss_density='relaxed', spin_scaling=None, relaxed_density=False)`:

| argument | meaning |
|---|---|
| `level` | `'adc2'` or `'adc3'` (`fold=True`: `'adc2'`) |
| `spin` | `'singlet'`, `'triplet'`, or `None` for both in one solve (`return_parity=True` labels the roots: +1 singlet, -1 triplet) |
| `route` | `'spinfree'` (default) or `'spinorbital'`, the arbiter |
| `numerics` | required: `None` is refused. `numerics.adc.conv_tol` is the eigenvalue tolerance (1e-8 Ha); `numerics.adc.dense_limit` the size below which the matrix is built and diagonalized |
| `frozen` | frozen core orbitals |
| `fold` | the folded, tiled, density-fitted solve of ADC(2) for large molecules; `numerics.layout.tile_gb` bounds a tile's memory |
| `environment` | a continuum (restricted, spin-free routes); the one attached to `mf` if `None` |
| `state_specific` | `'off'`, `'vertical'` or `'equilibrium'` (`fold=True`, in a continuum) |
| `ss_density` | `'relaxed'` (default), `'relaxed+pcm'` or `'unrelaxed'` |
| `spin_scaling` | `None`, `'scs'`, `'sos'` or a pair of factors (c_os, c_ss); `fold=True`, `level='adc2'` only |
| `relaxed_density` | with `fold=True, return_fold=True`: each root's orbital-relaxed difference density in `FoldResult.delta_density_relaxed` |

A solve of `eigh_distribute_min` configurations or more is distributed over
MPI ranks through ELPA ([Threads, MPI and GPUs](../parallel.md)). An
unconverged Davidson or fold root warns and is flagged in
`result.converged`.
