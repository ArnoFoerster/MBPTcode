# Analytic nuclear gradients

The code computes the forces on the nuclei for the states it computes the
energy of: the dRPA ground state, BSE@GW excited states, GW quasiparticle
energies, and the ADC(2) excited states with their MP2 ground state. The
forces are analytic: each is the exact derivative of the energy
the same calculation reports, not a finite difference. They follow the
Lagrangian formulation of Toelle,
[arXiv:2412.17085](https://arxiv.org/abs/2412.17085), and of Toelle, Kitsaras
and Loos, [arXiv:2507.02160](https://arxiv.org/abs/2507.02160), with the
iterative expansions of those papers replaced by closed forms. Geometry
optimization, vibrational analysis and rates ([properties](properties.md)) are
built on them.

## Running it

```python
from pyscf import dft, gto

from src.Base.declaration import Excitation, GroundState
from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse.surface_factory import potential_energy_surface


def pbe0(mol):
    mf = dft.RKS(mol, xc='pbe0')
    mf.grids.level = 4                      # see below
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-11, 200
    mf.kernel()
    return mf


mol = gto.M(atom='O 0 0 0.117; H 0 0.757 -0.469; H 0 -0.757 -0.469',
            basis='cc-pvdz')
s1 = potential_energy_surface(mol, pbe0, ground_state=GroundState('dft', 'pbe0'),
                              excitation=Excitation('singlet'),
                              numerics=Numerics(isdf={'level': 'G1'}))
grad, energy, info = s1.total_gradient(mol)
```

`grad` is dE/dR in Hartree/Bohr, one row per atom, `energy` the total energy
of the first singlet and `info['omega']` its excitation energy. The mean field
is passed as a function of the geometry, because every displaced geometry
needs its own; it must be converged tightly, since the gradient assumes the
orbitals are exactly stationary. A Kohn-Sham mean field should integrate its
exchange-correlation potential on pyscf's grid level 4: on the default level
3, range-separated hybrids such as LRC-wPBEh move the orbital energies in
small steps between nearby geometries, which GW carries into every
excitation energy and which spoils a force. The staged TADF run (`python -m
src.photophysics`) builds its mean fields on level 4 (`ScfNumerics.xc_grid`,
`--xc-grid`); the tests that check a force against finite differences use
level 5.
`numerics` names the ISDF interpolation grid by its accuracy level, as for
the [BSE](bse.md). `ground_state` says which energy the state
sits on (here the PBE0 total energy; `GroundState('rpa', 'hf')` gives the dRPA
ground state on Hartree-Fock), `excitation` which state (omit it for the
ground state), and `environment` an optional solvent or point charges.

### The quasiparticle scheme

Unless you name another, every excited-state calculation uses the same
quasiparticle scheme, A_sw. This holds for the command line, in the gas phase
and in every solvent, and for a direct call like the one above. A_sw takes
the self-energy's residues from the pole model (`residues='sop'`) and solves
orbitals that lie close together as one small quasiparticle Hamiltonian. It
also couples two such units when their energies come close along a walk, with
a coupling that is switched on smoothly as they approach (`QP_SWITCH`).

The older diagonal scheme D gives every orbital its own root, with nothing
coupled. It runs only where you ask for it by name: `QP_SCHEME_D` in Python,
`--no-qp-hamiltonian` on the command line. Continuing the example above:

```python
from src.Base.numerics.numerics import QP_SCHEME_D

s1_d = potential_energy_surface(mol, pbe0, ground_state=GroundState('dft', 'pbe0'),
                                excitation=Excitation('singlet'),
                                numerics=Numerics(isdf={'level': 'G1'},
                                                  qp=QP_SCHEME_D))
grad_d, energy_d, info_d = s1_d.total_gradient(mol)
```

Two more schemes take the self-energy at zero imaginary frequency, measured
from the middle of the gap, instead of at each orbital's own energy. Nothing
is continued to the real axis and no root is searched. `QP_SCHEME_LINEARIZED`
uses the self-energy matrix there together with its slope, which is the
Dyson equation to first order in the frequency; `QP_SCHEME_STATIC` leaves the
slope out, which places the levels too far from the gap by about 1/Z. Both
couple every pair of occupied and every pair of virtual orbitals, and the
levels far from the gap are the least accurate. They are asked for by name:

```python
from src.Base.numerics.numerics import QP_SCHEME_LINEARIZED

s1_lin = potential_energy_surface(mol, pbe0, ground_state=GroundState('dft', 'pbe0'),
                                  excitation=Excitation('singlet'),
                                  residues='linearized',
                                  numerics=Numerics(isdf={'level': 'G1'},
                                                    qp=QP_SCHEME_LINEARIZED))
```

They run in the gas phase, in a field of point charges and in a polarizable
continuum. In a continuum the self-energy keeps the bare interaction, and
the static reaction field is added to the finished quasiparticle matrix.
One case needs care: a molecule with a four-fold rotation or
rotation-reflection axis, such as allene, whose orbitals come in degenerate
pairs. There the levels of a pair depend slightly on which two orbitals the
mean field returned for it, so the energy is not fully defined. The solvation
loop (`--solvent-scheme scheme-b-eq`) does not have this problem: it puts the
solvent into the mean field, and this term is zero.

The self-energy can also be continued from the imaginary axis in place of the
pole model: a Padé fit through a number of points there, one per matrix
element, evaluated where the scheme needs it. It runs A_sw, the diagonal
scheme and the off-diagonal window, with the explicit set or with every
orbital (`qp_states=QPStates('all')`), in the gas phase:

```python
s1_pade = potential_energy_surface(mol, pbe0, ground_state=GroundState('dft', 'pbe0'),
                                   excitation=Excitation('singlet'),
                                   numerics=Numerics(isdf={'level': 'G1'},
                                                     qp={'continued_points': 16}))
```

A staged run takes `--qp-continued-points 16`. The fit magnifies small errors
of the values it goes through, so this route takes a few more time points than
the pole model does; a surface rebuilt along a walk never takes fewer than the
one before it. Three things to know. The fit
does not converge steadily with the number of points: more points can be worse,
so compare two numbers before trusting a last meV. The weights of the fit are
not all positive, so a good quasiparticle can have a pole strength Z slightly
above 1; a root is accepted up to Z = 2, and each above 1 is flagged
`z_outside`. An orbital for which the fit finds no quasiparticle leaves the
explicit set, as it does with the pole model.

To see what the explicit set itself costs, take the self-energy on the exact
poles of the direct RPA, where nothing is fitted:

```python
s1_exact = potential_energy_surface(mol, pbe0, ground_state=GroundState('dft', 'pbe0'),
                                    excitation=Excitation('singlet'),
                                    factorization='df',
                                    numerics=Numerics(qp={'exact_poles': True}))
```

A staged run takes `--qp-exact-poles --realization df_tau`. Run it a second
time with `qp_states=QPStates('all')`: the difference of the two is the error
of the explicit set and its outside curve. For A_sw it also holds the pairs
that couple with an orbital outside the set, and for the off-diagonal window
the pairs beyond the window, which has no cut when every orbital is explicit.
An orbital without a quasiparticle (pole strength 0.5 or less) then keeps a
fixed shift. The method diagonalizes a matrix over all pairs of an
occupied and a virtual orbital, so it is for small molecules: density-fitted
factors, one process, gas phase.

The energy of one quasiparticle level (`ChargedExcitation`) and the analytic
Hessian need the pole model and are refused on both. The entries that solve
quasiparticles of their own (`calc_qp_energy`, `evgw_eigenvalues`,
`qsgw_eigenvalues`, `solve_bse`, `run_low_level(..., qp=True)` of the
downfolding, `solve_qp_diagonal_space_time`, `solve_qp_energy_contour`,
`solve_qp_energy_imaginary_axis`, `solve_qp_energy_scgw` and
`steom_unrestricted`) refuse both settings too. `solve_qp_energy_space_time`
ignores them: a surface calls it with its own settings to choose the explicit
orbitals, and with `exact_poles` to place the outside curve, so these still
come from the ordinary Pade continuation. With `continued_points` the curve is
read off the self-energy the surface has already built.

Some residue routes cannot carry part of A_sw: the switched coupling needs
the pole model, `continued_points` or `exact_poles`, and the quasiparticle Hamiltonian cannot
run with `residues='pade'`. Such a choice is refused until that part is switched
off by name. Use `qp={'switch': None}` (`--no-qp-switch`) to keep the groups alone,
or `QP_SCHEME_D` (`--no-qp-hamiltonian`) for neither.

A photophysics run that walks an excited state (`src.photophysics`, any stage
beyond the vertical energies) takes the walk recipe unless it names another,
and the recipe fixes A_sw on the pole model. Such a run that names D or the
explicit residues is refused (a declaration raises `RecipeRefused`, the
command line stops with a message naming the option) until it also names the
opt-out: `recipe='none'` on the declaration, `--recipe none` on the command
line.

On the dRPA ground state (`GroundState('rpa', 'hf')`) and the states built on
it, two routes compute the same gradient:

| keywords | cost | use it for |
|---|---|---|
| default (`chi0='space-time'`, `factorization='isdf'`) | cubic in system size | larger molecules |
| `chi0='dense-qb'`, `factorization='four-index'` | O(N^6) | small molecules, or as a reference |

## How it works

The energy is written as a Lagrangian that is stationary in every quantity
the calculation solves for, so its derivative needs only the explicit
dependence on the nuclei plus one orbital-response (Z-vector) equation. That
one solve serves every energy a calculation reports. Each way of evaluating
the GW self-energy that has an adjoint ([GW](gw.md): contour deformation,
sum over poles, Laplace and explicit residues) and each environment
([Environments](environments.md)) has its own derivative, so the force
always belongs to the energy that was actually computed. The Pade
continuation has no adjoint and gives no force.

On the cubic route the Coulomb interaction is represented by an ISDF fit, and
the gradient differentiates that same fit, the one the SCF, GW and BSE steps
used. Under MPI the work of a force is split over the ranks in fixed pieces,
so the result does not depend on the number of ranks beyond the order of one
final sum (see [Threads and MPI](../parallel.md)).

Several excited states at one geometry, for example a singlet and a triplet,
can share one evaluation: the mean field, the factors, the screening and the
quasiparticle energies are computed once, then each spin is solved and each
force is taken from them. The numbers are the same as evaluating each state
on its own.

The same reverse pass gives the orbital-relaxed density of an excited state,
the derivative of its excitation energy with respect to the one-electron
Hamiltonian, which state-specific solvation reads
([Environments](environments.md)). It stops at the orbital response and does
not assemble the force it does not need.

### A cut basis (`--span`)

With `--span 1e-4` every SCF is solved in the span of the overlap
eigenvectors above the cut, their number counted once at the input geometry.
An excited-state chain freezes its reference's span (the AO coefficients) at
every other geometry, so the span moves only with the atomic functions and the
ordinary force is exact. The ground-state surface instead cuts again at each
geometry, so its span turns with the overlap matrix S. The force then adds
that turning (`span_response_force` in `src/gradients/mean_field_surface.py`):

    2 sum_spin sum_{d,k} (U_d^T F P U_k)_dk (U_d^T dS/dR U_k)_dk / (s_k - s_d)

Here U_d and U_k are the dropped and kept eigenvectors of S, s_d and s_k their
eigenvalues, F the Fock matrix and P the density of each spin. The term is
absent without a cut. It is refused (`SpanGapTooSmall`) where the gap at the
cut is below 5% of the smallest kept eigenvalue
(`SPAN_RESPONSE_GAP_MIN`). There a step of a few hundredths of a Bohr can
close the gap, so the slope says nothing about the next geometry. The span
record carries the gap ('gap', 'relative_gap').

A run that declares no cut takes the one pyscf 2.13 and later would take
inside every SCF (overlap eigenvalues below 1e-6, `OVERLAP_NULL_CUT`), with
every pyscf version, so the numbers do not depend on it. It counts the cut
once, at the input geometry, and holds that count along every walk; where
nothing lies below it the run is in the full basis. MBPTcode's own SCFs never take pyscf's cut, so none drops a direction
by itself; pyscf's setting is untouched outside them, and any other pyscf SCF
in the same process keeps pyscf's behaviour.
A geometry where a fresh cut would keep another number of directions is
flagged `orbital_count_changed`; the run carries on with the held count.

## Interchangeable surfaces

Every surface derives from one abstract class,
`PotentialEnergySurface` in `src/gradients/surface.py`: it gives the total
energy and gradient at a geometry, its mean field, a label, `refreeze`
(see [properties](properties.md)) and `identity()`, the record of what the
surface computes, which checkpoints and force caches are stamped with. A
surface also declares the further ingredients it provides (its excitation
energy, every excited state solved at a geometry, ...): its class attribute
`INGREDIENTS` names them, and `INGREDIENT_DOCS` in the same module lists
every ingredient a surface may provide. A property
asks for the ingredients it needs, so it works with any surface that
provides them, whatever method is behind it, and a surface that lacks one is
refused at the call with `MissingIngredient`, naming what is missing.

The code that every method uses (the orbital response, the derivative
integrals, the state models, the force of a density-fitted correlated
energy) lives in `src/gradients/` itself; each method's own part lives in a
subpackage: `rpa/` (the dRPA ground state and its screening), `gwbse/`
(GW-BSE, built on `rpa/`) and `adc/` (ADC(2)). See
[Source layout](../layout.md).

## ADC(2) forces

The ADC(2) force runs on the folded, density-fitted route
(`src/gradients/adc/`): the MP2 ground state plus the ADC(2) excitation
energy, with one orbital-response solve, on whole tensors or on tiles split
over MPI ranks. It is used through the state models of state-specific
solvation ([Environments](environments.md)), in the gas phase and in a
continuum, and drives the geometry optimizations of `python -m
src.photophysics solvated`.

## Examples

`examples/16_numerical_hessian_from_gradient.py` builds a vibrational analysis
from the gradient by central differences, and
`examples/15_excited_state_geometry_optimization.py` relaxes an excited state.

## What has an analytic force

Each row is an exact derivative of the energy the same calculation reports.
The declarations are in `src.Base.declaration`.

| state | how it is declared | routes |
|---|---|---|
| mean-field ground state (Hartree-Fock or Kohn-Sham) | `GroundState('dft', xc)` (`'hf'` for Hartree-Fock) | the force of the declared mean field |
| dRPA ground state, E_ref + (E_x^HF - E_xc) + E_c^dRPA | `GroundState('rpa', xc)` | `chi0='space-time'` with ISDF, or `'dense-qb'` with four-index integrals |
| singlet or triplet BSE@GW state | `Excitation(spin, root=1, kernel='bse')` | full BSE or Tamm-Dancoff (`kernel='bse-tda'`); the root is counted from 1 |
| ionized or attached state, E_0 -/+ the quasiparticle energy | `ChargedExcitation(orbital, charge_change)` with `charge_change` -1 or +1, `equilibrium=True` for the solvent relaxed around the charge | the GW routes of the excited states |
| ADC(2) excited state | the ADC(2) state models | folded, density-fitted, dense or tiled |
| RI-CC2 ground and excited state | `cc2_force(mol, mf, frozen, auxbasis, spin=..., root=...)` in `src.gradients.cc2.cc2_gradient`; `cc2_force_tiled` for large molecules | singlet and triplet (Ms = 0), RHF reference |
| CC3 ground and excited state | `cc3_force` in `src.gradients.cc3.cc3_gradient` | dense, on small molecules only (whole triples arrays) |

Three facts decide what a BSE@GW force needs.

- `Excitation(qp='evgw')` has no analytic force (the eigenvalue-self-consistent
  loop has no adjoint) and is refused at the declaration of a surface;
  `qp='g0w0'` is the default and is the declared kind.
- Every continuation has its own adjoint: contour deformation, the pole model
  (`'sop'`), the Laplace residues and the explicit residues, with a quasiparticle
  Hamiltonian of grouped orbitals where the scheme A_sw asks for one. The
  route `residues='pade'` has no adjoint, and the staged runs take it for
  vertical energies only; the continuation with a force is
  `continued_points`. The
  [quasiparticle scheme](#the-quasiparticle-scheme) section says what the
  default carries.
- A surface that cannot provide an ingredient a property asks for is refused
  with `MissingIngredient`, so a property never runs on a surface that
  cannot supply it.

## The CC2 force

CC2 forces use the Lagrangian of Haettig (J. Chem. Phys. 118, 7751 (2003))
for the ground state and of Koehn and Haettig (J. Chem. Phys. 119, 5021
(2003)) for an excited state,

    ground    L_0 = E_c(t) + tbar . Omega(t)
    excited   L_X = E_c(t) + <L| A(t) |R> + tbar_X . Omega(t)

stationary in the amplitudes t, the multipliers, and the left and right
eigenvectors L and R of the CC2 Jacobian A, with the doubles of RI-CC2
unfolded onto the singles. The force is the sum of the mean-field skeleton
force and a density-fitted correlation force from the relaxed densities,
with one orbital Z-vector solve. The energy it differentiates is
E_CC2 for the ground state and E_CC2 + omega for an excited one.

```python
from pyscf import gto, scf

from src.Base.numerics.numerics import Numerics
from src.gradients.cc2.cc2_gradient import cc2_force

mol = gto.M(atom='O 0 0 0.117; H 0 0.757 -0.469; H 0 -0.757 -0.469',
            basis='cc-pvdz', verbose=0)
mf = scf.RHF(mol).density_fit(auxbasis='cc-pvdz-jkfit')
mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-10
mf.kernel()
force, info = cc2_force(mol, mf, 1, 'cc-pvdz-ri', spin='singlet', root=0,
                        numerics=Numerics(cc3={'cc2_nroots': 1}))
print(force)               # dE/dR of the lowest CC2 singlet, Hartree/Bohr
print(info['omega'])       # its excitation energy, Hartree
```

The third argument is the number of frozen core orbitals. `spin=None` gives
the ground-state force. The mean field is the reference of the energy, so it
has to be converged tightly, as for every other force on this page.

## The STEOM force

STEOM-type G0W0 is a Tamm-Dancoff singles method that keeps its boson basis
small: the quasi-boson G0W0 problem (orbitals coupled to orbital-plus-boson
satellites) is decoupled line by line, holes against hole satellites and
particles against particle satellites, by a Bloch (Riccati) equation on a
window of orbitals around the frontier. The window has a smooth weight
(`steom_window.SmoothWindow`, twice continuously differentiable in the
orbital energies, so the surface is smooth); an index window gives a step
instead and serves as a check. The decoupling gives a static line Hamiltonian
and kernel amplitudes, and the singles matrix on them is

    A_ia,jb = delta_ij Fbar_ab - delta_ab Fbar_ij + kappa (ia|jb) - (ij|ab)
              + (screened terms through the bosons),

with kappa = 2 for singlets and 0 for triplets. A is not symmetric. Its
lowest roots come from a non-symmetric Davidson solver, each trial vector
at N⁴ cost. Unrestricted (UHF/UKS) references, spin-conserving and
spin-flip, are in `src.SingleReference.GW.steom_unrestricted`.

Two surfaces give the root and its nuclear force; both are in
`src.gradients.gwbse`, and both take a spin (`'singlet'` or `'triplet'`),
a root by index (lowest first) and a window:

| surface | bosons and integrals | module |
|---|---|---|
| `STEOMSurface` | every RPA mode, full four-index integrals | `steom_adjoint` |
| `STEOMProjectedSurface` | grid-subspace bosons from the ISDF numerics, factored couplings, never an (n, n, n_S) array | `steom_projected_adjoint` |

`STEOMSurface` is the validation reference. `STEOMProjectedSurface` is the
route that scales; `numerics` is required. Its total energy is the mean
field's own E_0 plus the STEOM root, with the mean field's force added to
the root's, so it reads as a surface of a ground state `'dft'` (the mean
field is an ISDF-K one, held on the reference's frames so that E_KS is one
smooth function of the nuclei). `steom_numerics(**sections)` builds the
`Numerics` with the pivoted-Cholesky cut of the grid subspace that a walk takes
(1e-10); the sections you pass (`isdf=`, `bse=`, ...) are kept.

The cut decides how many bosons are left out, and leaving bosons out puts the
root too high: by about 50 meV at 1e-8 in def2-TZVPP. The force is the
derivative of the energy at every cut. Walk with the default at 40 vectors per
orbital, 4 to 7 meV too high for the molecules tested, and take the energy at
the final geometry once more with
`isdf={'level': 'G2', 'subspace': {'ratio': 40.0, 'prune_tol': 1e-12}}`, which
is within 1 meV of the exact RPA bosons. Build that surface without the walk's
`points_file`: a file belongs to one geometry and one set of grid settings, and
is refused under others.

A walk through a crossing should follow the state instead of its number:
`follow='overlap'` takes, at each geometry, the root that overlaps most with
the one of the last geometry the walk accepted.

The grid subspace's discrete choices are decided once at the reference
geometry and held (frozen selection). `points_file` names an `.npz` that
keeps them: it is read where it exists and written otherwise, so a resumed
walk runs on the same surface. `refreeze` decides them again at a new
reference.

```python
from pyscf import gto, scf

from src.gradients.gwbse.steom_projected_adjoint import (STEOMProjectedSurface,
                                                         steom_numerics)

mol = gto.M(atom='O 0 0 0.117; H 0 0.757 -0.469; H 0 -0.757 -0.469',
            basis='cc-pvdz', verbose=0)


def tight(m):
    mf = scf.RHF(m)
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-9
    return mf.run()


numerics = steom_numerics(isdf={'level': 'G2'}, bse={'nroots': 4})
surface = STEOMProjectedSurface(mol, 'singlet', 0, scf=tight, numerics=numerics,
                                points_file='steom_points.npz')
gradient, omega, diagnostics = surface.excitation_gradient()
print(omega, abs(gradient).max())
```

`qp.continued_points` and `qp.exact_poles` belong to the GW-BSE surfaces;
both STEOM surfaces refuse them.

Not offered: an analytic Hessian of a STEOM root (`hessian` raises
`NotImplementedError`). The surface is a Python-level surface; the staged
photophysics command line does not declare it.
