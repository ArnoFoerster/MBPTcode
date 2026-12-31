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
quasiparticle scheme, A_sw. It reads the self-energy from a model with a few poles
and couples orbitals that lie close together in energy, with a coupling that is
switched on smoothly as they approach. This holds for the command line, for a call
like the one above, in the gas phase and in every solvent.

The other schemes (diagonal, full, linearized at zero frequency), the other routes to
the self-energy (analytic continuation, exact poles), the choice of the explicitly
solved orbitals and the command-line options for all of them are on the page
[Quasiparticle schemes for excited states](quasiparticle-schemes.md).

### Two routes to the same gradient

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
always belongs to the energy that was actually computed. The plain Padé
continuation `residues='pade'` has no adjoint and gives no force; the
continuation with a force is `continued_points`
([Quasiparticle schemes](quasiparticle-schemes.md)).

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
([Excited states in a solvent](solvated-excited-states.md)). It stops at the orbital response and does
not assemble the force it does not need.

### A cut basis (`--span`)

With `--span 1e-4` every SCF is solved in the span of the overlap
eigenvectors above the cut, their number counted once at the input geometry.
An excited-state chain freezes its reference's span (the AO coefficients) at
every other geometry, so the span moves only with the atomic functions and the
ordinary force is exact. The ground-state surface instead cuts again at each
geometry, so its span turns with the overlap matrix S. The force then adds
that turning (`span_response_force` in `src/gradients/mean_field_surface.py`):

```math
2 \sum_{\mathrm{spin}} \sum_{d,k} \frac{\left(U_d^T F P\, U_k\right)_{dk} \left(U_d^T \frac{\mathrm{d}S}{\mathrm{d}R}\, U_k\right)_{dk}}{s_k - s_d}
```

Here $U_d$ and $U_k$ are the dropped and kept eigenvectors of S, $s_d$ and $s_k$ their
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
solvation ([Excited states in a solvent](solvated-excited-states.md)), in the gas phase and in a
continuum, and drives the geometry optimizations of `python -m
src.photophysics solvated`.

## Examples

`examples/16_numerical_hessian_from_gradient.py` builds a vibrational analysis
from the gradient by central differences, and
`examples/15_excited_state_geometry_optimization.py` relaxes an excited state.
[Geometry optimization](geometry-optimization.md) explains the optimizer and how to
restart it, and [Vibrations](vibrations.md) the second derivatives.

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

```math
\begin{aligned}
\text{ground:}\quad & L_0 = E_c(t) + \bar t \cdot \Omega(t) \\
\text{excited:}\quad & L_X = E_c(t) + \langle L | A(t) | R \rangle + \bar t_X \cdot \Omega(t)\end{aligned}
```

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

The roots of STEOM-GW-BSE have an analytic force of their own, see
[STEOM-GW-BSE](steom.md).
