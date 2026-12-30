# STEOM-GW-BSE

STEOM-GW-BSE is another way from GW to excitation energies. The standard way
([BSE](bse.md)) solves a quasiparticle equation for each orbital and then the
Bethe-Salpeter equation. Here no quasiparticle equation is solved. A similarity
transformation removes the coupling between an electron and the excitations that
surround it, and what remains is a matrix over single excitations, whose eigenvalues
are the excitation energies. The name comes from the similarity-transformed
equation-of-motion method of coupled-cluster theory, which works in the same way.

**When to use it.** To compare with BSE@GW, and where picking a quasiparticle root is
a problem: here there is no root to pick. For ordinary excitation energies and
geometry optimizations the BSE surfaces offer more: solvents, ionized states, a
staged command line and an analytic Hessian.

## What is solved

GW can be written as an eigenvalue problem in which each orbital p couples to
"satellites": another orbital k together with one excitation S of the direct RPA. Its
size makes it useless as it stands. The method decouples the orbitals from the
satellites, the occupied orbitals from those with an occupied k, and the virtual
orbitals from those with a virtual k. This needs the solution X of a nonlinear matrix
equation, a Bloch (or Riccati) equation. The result is a static matrix Fbar between
the occupied orbitals and between the virtual orbitals, which takes the place of the
quasiparticle energies.

The excitation energies are the eigenvalues of a matrix over pairs of an occupied
orbital (i, j) and a virtual one (a, b):

```math
A_{ia,jb} = \delta_{ij} \bar F_{ab} - \delta_{ab} \bar F_{ij} + \kappa\, (ia|jb) - (ij|ab) + (\text{terms screened through the excitations } S) ,
```

with $\kappa$ = 2 for singlets and 0 for triplets. A is not symmetric, so it has separate
left and right eigenvectors; the force needs both. There are no de-excitations: the
method is of Tamm-Dancoff type.

**The window.** The Bloch equation is solved for orbitals near the gap. The remaining
ones are treated to first order. A weight that falls smoothly from one to zero over 2 eV
joins the two (`SmoothWindow` in `src.SingleReference.GW.steom_window`), so the energy
stays smooth when an orbital leaves the window during a geometry optimization.

## Two surfaces

| surface | excitations and integrals | use |
|---|---|---|
| `STEOMSurface` (`src.gradients.gwbse.steom_adjoint`) | every excitation of the direct RPA, exact integrals | the reference, for small molecules |
| `STEOMProjectedSurface` (`src.gradients.gwbse.steom_projected_adjoint`) | a compact set of excitations from an interpolation grid ([ISDF](isdf-low-scaling.md)), factorized integrals | everything else |

Both take a spin (`'singlet'` or `'triplet'`), a root counted from 0 and a window, and
give the energy and the analytic force:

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
surface = STEOMProjectedSurface(mol, 'singlet', 0, scf=tight, numerics=numerics)
gradient, omega, diagnostics = surface.excitation_gradient()
print('excitation energy %.4f eV' % (omega * 27.2114))
print('largest element of its gradient %.4f Ha/Bohr' % abs(gradient).max())
```

```text
excitation energy 8.3485 eV
largest element of its gradient 0.1164 Ha/Bohr
```

`excitation_gradient` differentiates the excitation energy, `total_gradient(mol)` the
total energy: the mean field's energy plus the root. The surface goes into every
optimizer ([Geometry optimization](geometry-optimization.md)). Its Hessian is numerical;
`hessian` is refused.

`examples/32_steom_gw_bse.py` compares the two surfaces, checks a force element against
a finite difference, and computes an open-shell molecule:

```text
water, cc-pVDZ, excitation energies in eV
             all modes  grid subspace
singlet         8.3701         8.3485
triplet         7.5438         7.5421

dE/dz of oxygen: analytic -0.109929, finite difference -0.109931 Ha/Bohr

OH radical, spin-conserving, eV: [0.254 5.016 8.326]
```

The small difference between the columns comes from the excitations and integrals that the
compact representation leaves out: 22 meV for the singlet and 2 meV for the triplet.

## Settings that matter

**How many excitations are kept.** `steom_numerics(**sections)` builds the `Numerics` for
a geometry optimization and keeps the sections that you pass. Its cut (`prune_tol=1e-10`)
leaves out the least important excitations, and leaving some out makes the energy too
high. With the cut at 1e-8 it was about 50 meV in def2-TZVPP; with the default, at 40
vectors per orbital, 4 to 7 meV for the molecules tested. The force is the exact
derivative of the energy at every cut. For the final energy at the relaxed geometry use

    isdf={'level': 'G2', 'subspace': {'ratio': 40.0, 'prune_tol': 1e-12}}

which was within 1 meV of the full set of excitations.

**Storing the frozen choices.** The surface decides once, at the first geometry, which
grid points and vectors it uses. `points_file='steom_points.npz'` stores the decision and
reads it when the file exists, so a resumed optimization runs on the same surface. A file
belongs to one molecule, reference geometry and grid setting and is refused under others;
build the final-energy surface without it. `refreeze` decides afresh at a new geometry.

**Crossing states.** `follow='overlap'` takes at each geometry the root most similar to
the one at the last accepted geometry. The default, `'index'`, always takes the root with
the given number.

`numerics.bse.nroots` is the number of roots solved; it has to exceed `root`.

## Open shells

`steom_unrestricted` in `src.SingleReference.GW.steom_unrestricted` gives the excitation
energies on an unrestricted mean field. `spin='conserving'` keeps the spin of the
electron, `'flip_up'` and `'flip_down'` turn it. It gives energies only and no force. The
last lines of the example above show the call.

## Limits

- The surfaces have no solvent of their own, and the staged command line does not offer
  them.
- `qp.continued_points` and `qp.exact_poles` belong to the BSE@GW surfaces and are
  refused.
- The Bloch equation can fail to converge for a very small gap; the call then stops with
  an error.
