# Geometry optimization of ground and excited states

This page shows how to relax a molecule on the surface of any state the code has a
force for, how to store a long optimization and take it up again, and which safety
nets there are. The forces themselves are described in
[Analytic nuclear gradients](gradients.md).

## Relaxing one state

```python
from pyscf import gto, scf

from src.Base.declaration import Excitation, GroundState
from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse.surface_factory import potential_energy_surface
from src.properties.optimize import relax


def rhf(mol):
    mf = scf.RHF(mol).density_fit(auxbasis='cc-pvdz-jkfit')
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-10, 200
    mf.kernel()
    return mf


mol = gto.M(atom='C 0 0 0; O 0 0 1.208; H 0 0.943 -0.588; H 0 -0.943 -0.588',
            basis='cc-pvdz', verbose=0)
surface = potential_energy_surface(mol, rhf, ground_state=GroundState('rpa', 'hf'),
                                   excitation=Excitation('triplet', kernel='bse-tda'),
                                   numerics=Numerics(isdf={'level': 'G1'}))
relaxed, info = relax(surface, mol, engine='cartesian', verbose=False)
print('converged:', info['converged'])
print('largest force left: %.1e Ha/Bohr' % info['opt_grad_max'])
print('C=O bond: %.3f Angstrom'
      % (abs(relaxed.atom_coords()[1] - relaxed.atom_coords()[0]).max() * 0.529177))
```

```text
converged: True
largest force left: 2.4e-04 Ha/Bohr
C=O bond: 1.323 Angstrom
```

`relax(surface, mol, engine='auto', ...)` returns the relaxed molecule and a record.
With `engine='auto'` it uses
[geomeTRIC](https://github.com/leeping/geomeTRIC), which steps in internal
coordinates, when that package is installed, and otherwise the Cartesian
trust-region optimizer of the code (`engine='cartesian'`). `info['optimizer']` says
which one ran.

Always look at `info['converged']`. If it is `False`, `info['status']` gives the reason
in words. A common one is `trust radius collapsed`: no step, however short, lowered the
energy as the force promised, so the surface is not smooth there. Typical causes are two
states or two orbitals that cross. The default quasiparticle scheme is made to stay smooth
when two orbitals meet, the diagonal one is not
([Quasiparticle schemes](quasiparticle-schemes.md)).

For the energies of a state at its own minimum you do not have to do this by hand:
`calc_adiabatic_excitation` and `calc_adiabatic_gap` relax both states of a
difference and return the vertical, emission and adiabatic energies
([Properties](properties.md#energies-of-one-state-vertical-emission-adiabatic),
`examples/15_excited_state_geometry_optimization.py`).

## What happens during an optimization

**The start is displaced a little.** The surface of an excited state has the
symmetry of the molecule. An optimization that starts on a symmetric geometry stays
symmetric and can end on a saddle point. An excited-state optimization therefore
starts from a tiny fixed random displacement, at most 0.02 Bohr per component.
`nudge=0` starts exactly at the input.

**Steps are checked.** A step that raises the energy, or at which the state is lost,
is rejected and tried again shorter. An SCF or BSE failure at a trial geometry does
not end the optimization. After a rejected step both optimizers keep the curvature they
have learned.

**The surface keeps some choices fixed.** For example, which orbitals get a full
quasiparticle solve is decided once at the start, so that the energy is one smooth
function. Far from the start these choices may no longer be the best ones. With
`refreeze=1` they are made again at the minimum, and the optimization is repeated
until such a rebuild moves the energy by less than 3 meV, at most four times. A walk
that still drifts keeps its last geometry and is flagged `refreeze_not_converged`.

**The state may stop being an excited state.** When a singlet drops below the
closed-shell ground state it stands on, the optimization ends there, and the record
names the geometry: the single-reference ground state is no longer the lowest one.
A triplet below the closed-shell state is ordinary physics (a carbene, for example).
Its optimization goes on to the minimum and is flagged.

## Storing an optimization and resuming it

Pass a function as `checkpoint`. It is called after the start and after every
accepted step with the complete state of the optimization, which you store. Pass a
stored state as `resume` to go on from there. The resumed run takes the steps the
uninterrupted one would have taken. The Cartesian optimizer finds what it had learned
about the curvature in the stored state; geomeTRIC is led once more through the stored
points of its run, without a new calculation at any of them. If it asks for another
geometry than before, for example because its version or the convergence thresholds have
changed, the run warns (`WalkNotRepeated`) and starts afresh from the last accepted
geometry.

```python
import os
import pickle


def store(state):
    with open('walk.new', 'wb') as f:
        pickle.dump(state, f)
    os.replace('walk.new', 'walk.pkl')       # a crash never leaves half a file


def stored():
    if not os.path.exists('walk.pkl'):
        return None
    with open('walk.pkl', 'rb') as f:
        return pickle.load(f)


relaxed, info = relax(surface, mol, engine='cartesian', verbose=False,
                      checkpoint=store, resume=stored())
print('converged:', info['converged'])
```

```text
converged: True
```

Run a second time, the script reads `walk.pkl` and continues. Only load files that
you wrote yourself: a pickle file can run code when it is read.
`examples/29_solvated_excited_state_minimum.py` shows that a resumed optimization
ends at the same energy. A staged run (`python -m src.photophysics`) stores its
optimizations by itself: launch the same command again, and it continues.

## Did it find a minimum?

A small force does not tell a minimum from a saddle point; the second derivatives do.
`escape_saddle` in `src.properties.optimize` takes the Hessian at the end point and,
if there is a direction of negative curvature, displaces the molecule along it,
relaxes again and tests once more. On the command line `--saddle-check 1` does this
for the excited states and `--s0-saddle-check` for the ground state. How to get
Hessians is on the page [Vibrations](vibrations.md).

## Settings

`Numerics(walk={...})`:

| field | default | meaning |
|---|---|---|
| `max_cycle` | 50 | largest number of steps |
| `trust`, `trust_max`, `trust_min` | 0.1, 0.5, 0.002 Bohr | first, largest and smallest step length of the Cartesian optimizer |
| `ground_max_cycle`, `ground_trust` | 100, 0.3 Bohr | the same for a mean-field ground state (`relax_ground_state`) |

Arguments of `relax`:

| argument | meaning |
|---|---|
| `nudge` | the start displacement in Bohr; 0 for none |
| `refreeze` | 1 makes the fixed choices again at the minimum (see above) |
| `hess_init` | a first guess of the Hessian. The ground state's (from `normal_modes`), or `info['hessian']` of another state's optimization, usually saves steps |
| `conv` | thresholds that replace the defaults: largest force 4.5e-4 Ha/Bohr, root mean square 3e-4, largest step 1.8e-3 Bohr, root mean square 1.2e-3 |
| `hold` | a point group to stay in (`src.Base.geometry.point_group.held_point_group(mol)`), so that the state keeps its symmetry label |

The record holds `converged`, `status`, `cycles`, `energy`, `opt_grad_max` (largest
force left), `hessian` (the optimizer's estimate, not the exact one), and `history`
with energy, force and excitation energy of every step. A step whose evaluation was
flagged names the flags in its history entry.

An optimization that ran out of steps while the energy was still falling is flagged
`walk_budget_exhausted_descending`: continue it. Other events are explained in
[Warnings, flags and refusals](../warnings.md).
