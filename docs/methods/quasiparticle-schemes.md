# Quasiparticle schemes for excited states

An excitation energy by BSE@GW, and the force on the nuclei that goes with it,
need the quasiparticle energies of the orbitals: the energies at which the
molecule gives off or takes up an electron. There are several ways to get them
from the GW self-energy. This page explains the choices, says which one to
take, and shows how to ask for it.

Two choices are independent of each other:

- the **scheme** says which elements of the self-energy enter, and at which
  energy they are taken;
- the **route** says how the self-energy, which the code computes on the
  imaginary axis, reaches the real energies that a scheme asks for.

The defaults (the switched scheme on the pole model) are the ones to use unless
you have a reason. They hold for a Python call, for the command line, in the gas
phase and in every solvent.

## Which one for which question

| you want | take | how |
|---|---|---|
| a geometry optimization or a spectrum | the default | nothing to set |
| to see what the coupling between orbitals does | the diagonal scheme beside the default | `qp=QP_SCHEME_D` |
| no root search and no selection of orbitals | the linearized scheme | `residues='linearized'`, `qp=QP_SCHEME_LINEARIZED` |
| a check of the pole model | the continued self-energy | `qp={'continued_points': 16}` |
| the reference value of a small molecule | the exact poles | `qp={'exact_poles': True}`, `factorization='df'` |
| to see what leaving orbitals out costs | the exact poles, twice: with the default set and with every orbital | `qp_states=QPStates('all')` |

## The equations

The quasiparticle energy of orbital p solves

```math
E_p = \varepsilon_p + \langle p | \Sigma_x - v_{xc} | p \rangle + \mathrm{Re}\, \langle p | \Sigma_c(E_p) | p \rangle .
```

Here $\varepsilon_p$ is the mean-field orbital energy, $\Sigma_x$ the exact exchange, $v_{xc}$ the
exchange-correlation potential of the mean field (the two cancel for
Hartree-Fock) and $\Sigma_c$ the correlation part of the GW self-energy, which
depends on the energy. The pole strength

```math
Z_p = \frac{1}{1 - \mathrm{d}\Sigma_c / \mathrm{d}E}
```

is the share of the electron that the quasiparticle carries. Where Z is below one
half, the weight is spread over several energies and there is no single
quasiparticle.

This equation is diagonal: every orbital is treated on its own. The self-energy
is a matrix, though, and its elements between two orbitals p and q matter when the
two lie close in energy. The schemes differ in how they treat these elements:

| scheme | elements between orbitals | settings (`Numerics(qp=...)`) |
|---|---|---|
| **diagonal**, called D | none | `QP_SCHEME_D` |
| **switched**, called A_sw (default) | between orbitals that lie close, with a factor that falls smoothly from 1 to 0 as they move apart | none |
| **full** | between every two occupied and every two virtual orbitals within an energy window of the gap | `{'offdiagonal': True, 'switch': None}` |
| **linearized** | all of them, with the self-energy at zero imaginary frequency and its slope | `QP_SCHEME_LINEARIZED` |
| **static** | as linearized, without the slope | `QP_SCHEME_STATIC` |

**Why the default switches.** Along a geometry optimization two orbitals can
approach each other and exchange their character. The switched scheme couples two
levels fully when their quasiparticle energies are closer than 0.03 Ha, not at all
beyond 0.1 Ha, and in between with a smooth factor (`switch=(0.03, 0.1)`), so the
energy stays smooth while the two pass each other. Orbitals closer than 1e-4 Ha
are solved together as one group (`degeneracy_tol`).

The elements between orbitals are taken at the middle of the mean-field gap, and
the diagonal at each orbital's own energy. This is mode B of Kotani, van
Schilfgaarde and Faleev, Phys. Rev. B 76, 165106 (2007).

**The linearized scheme.** Here the self-energy is never needed away from the
imaginary axis. With energies measured from mu, the middle of the gap,

```math
\begin{aligned}F &= \varepsilon + \Sigma_x - v_{xc} + \Sigma_c(0) - \mu , \\
M &= 1 - \left. \frac{\mathrm{d}\Sigma_c}{\mathrm{d}(i\omega)} \right|_{\omega = 0} , \\
H &= \mu + M^{-1/2} F M^{-1/2} .\end{aligned}
```

H is one Hermitian matrix. Its occupied and its virtual block enter the BSE. To
first order in the frequency this is the Dyson equation itself. It is the one-shot
form of the scheme of Kutepov, Oudovenko and Kotliar, Comput. Phys. Commun. 219,
407 (2017). No root is searched, no orbital is selected, and no root has to be
followed from one geometry to the next. The expansion is around the gap, so levels
far from it are the least accurate. The static scheme sets M = 1, which places a
level too far from the gap by a factor of about 1/Z; it is there for comparison.

## A first calculation

```python
from pyscf import dft, gto

from src.Base.declaration import Excitation, GroundState
from src.Base.numerics.numerics import (QP_SCHEME_D, QP_SCHEME_LINEARIZED,
                                        Numerics)
from src.gradients.gwbse.surface_factory import potential_energy_surface


def pbe0(mol):
    mf = dft.RKS(mol, xc='pbe0')
    mf.grids.level = 4
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-9, 200
    mf.kernel()
    return mf


mol = gto.M(atom='O 0 0 0.117; H 0 0.757 -0.469; H 0 -0.757 -0.469',
            basis='cc-pvdz', verbose=0)


def lowest_singlet(qp, grid={'level': 'G1'}, **route):
    surface = potential_energy_surface(
        mol, pbe0, ground_state=GroundState('dft', 'pbe0'),
        excitation=Excitation('singlet'),
        numerics=Numerics(isdf=grid, qp=qp), **route)
    gradient, energy, info = surface.total_gradient(mol)
    return info['omega'] * 27.2114, abs(gradient).max()


print('switched   %.3f eV, largest force %.4f' % lowest_singlet({}))
print('diagonal   %.3f eV, largest force %.4f' % lowest_singlet(QP_SCHEME_D))
print('linearized %.3f eV, largest force %.4f'
      % lowest_singlet(QP_SCHEME_LINEARIZED, residues='linearized'))
```

It prints

```text
switched   7.567 eV, largest force 0.1392
diagonal   7.567 eV, largest force 0.1392
linearized 7.809 eV, largest force 0.1352
```

`examples/27_quasiparticle_schemes.py` runs six combinations on formaldehyde:

```text
scheme              self-energy         S1 / eV  max |dE/dR|
switched (default)  pole model            3.616      0.14839
diagonal            pole model            3.616      0.14839
full, 20 eV window  pole model            3.650      0.14695
linearized          imaginary axis        3.742      0.14722
switched            Pade, 16 points       3.616      0.14839
switched            exact poles           3.617      0.14842
```

In this molecule no two orbitals that matter lie close together, so the switched and the
diagonal scheme give the same number, and the three routes agree to about 1 meV. The full
scheme lies 34 meV higher and the linearized one 126 meV higher than the switched one.
That spread is what the choice of a scheme means here; another molecule gives other
numbers, so compare the schemes on yours.

On the command line the schemes are options of a staged run
([Photophysics of an emitter](photophysics.md)):

| scheme or route | options |
|---|---|
| switched, pole model | none |
| diagonal | `--no-qp-hamiltonian` |
| groups of degenerate orbitals only | `--no-qp-switch` |
| full, 20 eV window | `--qp-offdiagonal --no-qp-switch` |
| linearized, static | `--residues linearized --no-qp-hamiltonian`, `--residues static --no-qp-hamiltonian` |
| continued from 16 points | `--qp-continued-points 16` |
| exact poles | `--qp-exact-poles --realization df_tau` |

A run that walks an excited state takes a fixed set of choices, the *walk
recipe*: the switched scheme on the pole model, for the orbitals the pole model
admits. A run that names something the recipe fixes, such as the diagonal scheme,
is refused until it also says `--recipe none` (in Python `recipe='none'` on the
declaration, otherwise `RecipeRefused`). This keeps a walk from changing its
scheme by accident.

## The route: how the self-energy reaches real energies

The switched, diagonal and full schemes need Sigma_c at the energy of each
orbital. Three routes give it, all with an analytic force:

**The pole model** (default, `residues='sop'`). The screened interaction is fitted
on the imaginary axis by a sum of a few poles (`n_poles=12`). The self-energy then
has a closed form at every energy. The model holds for orbitals not too far from
the gap; which ones, is decided once per surface (next section).

**Analytic continuation** (`continued_points=16`). The self-energy matrix is
computed at a number of points on the imaginary axis, and a Padé fraction, a ratio
of two polynomials, is put through the points for each element. Three things to
know:

- The fit magnifies small errors of its input, so this route takes a finer time
  grid than the pole model. A surface rebuilt along a walk never takes a coarser
  one than the surface before it.
- It does not converge steadily with the number of points. Compare two numbers,
  for example 12 and 16, before you trust the last meV.
- The weights of the fit are not all positive, so a good quasiparticle can have a
  pole strength slightly above 1. A root is accepted up to Z = 2, and each above
  1 is flagged `z_outside`. A continuation read close to one of its own weak poles
  raises a flag of its own ([Warnings](../warnings.md)).

It runs in the gas phase and in a continuum; there the full scheme is refused.

**The exact poles** (`exact_poles=True`). The self-energy is summed over every
excitation of the direct RPA. Nothing is fitted, so this is the reference. The
method diagonalizes a matrix over all pairs of an occupied and a virtual orbital,
and its cost grows with the fifth to sixth power of the size. Use it for small
molecules, with density-fitted factors (`factorization='df'`), on one process, in
the gas phase.

Only the pole model has an analytic Hessian and serves the energy of an ionized
state (`ChargedExcitation`). Both are refused on the other two routes. Entries that
solve quasiparticles of their own (`calc_qp_energy`, `evgw_eigenvalues`,
`qsgw_eigenvalues`, `solve_bse`, `run_low_level(..., qp=True)` of the downfolding,
`solve_qp_diagonal_space_time`, `solve_qp_energy_contour`,
`solve_qp_energy_imaginary_axis`, `solve_qp_energy_scgw`, `steom_unrestricted`)
refuse the two settings as well. `solve_qp_energy_space_time` ignores them: a
surface calls it with its own settings to choose the explicit orbitals.

Two older routes take the residues of the self-energy explicitly
(`residues='explicit'` or `'laplace'`). They cannot carry the switched pairs, so
name `qp={'switch': None}` with them. `residues='pade'` is a plain continuation for
energies at one geometry. It has no force and no quasiparticle matrix; for a
continuation with a force take `continued_points`.

## Which orbitals are solved: the explicit set

Solving the quasiparticle equation for every orbital is neither necessary nor
always possible: an orbital far from the gap may have no single quasiparticle. The
surface therefore solves an **explicit set** and shifts the remaining orbitals by
an amount that is fixed at the first geometry. Name the set with
`qp_states=QPStates(...)`:

| `QPStates(...)` | the set |
|---|---|
| `'admitted'` (default in Python and in walks) | the orbitals close enough to the gap for the pole model to hold |
| `'adaptive'` (default of a staged single point) | those of the admitted orbitals that a given excitation needs, so that the error stays below `tol_meV` |
| `'valence'` | the valence orbitals and `extra_virtuals` virtual ones |
| `'all'` | every orbital |

An orbital whose root has a pole strength of 0.5 or less leaves the set and is
flagged `qp_low_weight_outside`. The shift outside the set is either constant per
tier (`outside_scissor='tiers'`, the Python default) or follows a smooth curve
through the solved orbitals (`'curve'`, which walks use).

What does this cost? Take the exact poles, once with the default set and once with
every orbital. The difference of the two energies is the error of the set and of
its outside shift:

```python
from src.Base.declaration import QPStates

for states in ('admitted', 'all'):
    omega, _ = lowest_singlet({'exact_poles': True}, grid={}, factorization='df',
                              qp_states=QPStates(states))
    print(f'{states:10s}{omega:.4f} eV')
```

```text
admitted  7.5668 eV
all       7.5809 eV
```

The density-fitted route has no interpolation grid, so `isdf` stays empty here. A setting
that the chosen route does not read is refused.

The default set gives a value 14 meV below that of the full set here. For the switched scheme the difference also holds the pairs that couple with an
orbital outside the set, and for the full scheme the pairs beyond its window,
which has no cut when every orbital is explicit. An orbital without a
quasiparticle keeps a fixed shift in either run.

## In a solvent

In a polarizable continuum the self-energy keeps the bare Coulomb interaction, and
the answer of the solvent to the added charge is added to the finished energy
([Environments](environments.md)). All schemes run there, except the full scheme on
a continued self-energy.

One case needs care with the linearized and the static scheme. In a molecule with
a four-fold rotation or rotation-reflection axis, such as allene, some orbitals
come in degenerate pairs. The levels of such a pair then depend slightly on which
two orbitals the mean field returned for it, so the energy is not fully defined.
The self-consistent solvation loop (`--solvent-scheme scheme-b-eq`) does not have
this problem: it puts the solvent into the mean field, and this term is zero.

## All settings

These are fields of `Numerics(qp={...})`. `calc_qp_energy` reads `f_ov` and
`static_update` of the same section for a different purpose
([GW](gw.md)).

| field | default | meaning |
|---|---|---|
| `hamiltonian` | `True` | solve groups of orbitals closer than `degeneracy_tol` as one matrix |
| `switch` | (0.03, 0.1) Ha | full coupling below the first energy difference, none above the second; `None` switches it off |
| `offdiagonal` | `None` | `True` couples all orbitals within 20 eV of mid-gap, a number (Ha) sets another window; needs `switch=None` |
| `offdiagonal_at` | `'mu'` | mode B, the only choice for a new run |
| `ks_block` | on | two orbitals whose mean-field energies nearly agree are solved together at the mean of their energies |
| `degeneracy_tol` | 1e-4 Ha | orbitals closer than this form a group |
| `n_poles` | 12 | poles of the pole model |
| `continued_points` | `None` | number of points of the continuation |
| `exact_poles` | `False` | the self-energy on every pole of the direct RPA |
| `outside_scissor` | `'tiers'` | shift outside the explicit set: `'tiers'` or `'curve'` |
| `beyond_reach` | `'explicit'` | where an orbital goes that the pole model does not hold for: `'explicit'` (solved on the explicit residues) or `'outside'` (shifted) |

## What to look at in the result

`info` of `total_gradient` and the records of a staged run carry the flags raised
on the way. The ones that concern quasiparticles:

| flag | meaning |
|---|---|
| `z_outside` | a pole strength outside (0, 1]; on the continued route values slightly above 1 are normal |
| `no_root` | no quasiparticle found; the level is NaN |
| `qp_low_weight_outside` | an orbital without a clear quasiparticle left the explicit set |
| `qp_beyond_reach_outside` | the pole model does not hold for an orbital, which left the set |
| `qp_offdiagonal_window_cut` | orbitals outside the window of the full scheme |
| `qp_inverse_z_below_one` | linearized scheme: a quadrature error of the time grid |

The complete list, with what each one means for the result, is on the page
[Warnings, flags and refusals](../warnings.md).
