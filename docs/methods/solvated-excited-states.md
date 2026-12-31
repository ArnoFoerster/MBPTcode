# Excited states in a solvent

This page is about the energies, geometries and forces of excited states in a
polarizable continuum. The continuum itself, the choice of a solvent and of a
cavity, and the solvation of ground and ionized states are on the page
[Environments](environments.md).

## The picture

The solvent is a dielectric around a cavity in the shape of the molecule. The
charge distribution of the molecule induces charges on the surface of the cavity,
and these act back on the molecule. The solvent answers on two time scales:

- the **fast** part, the electrons of the solvent, follows every change at once.
  Its dielectric constant is eps_inf, the square of the refractive index;
- the **slow** part, the turning of the solvent molecules, needs picoseconds.
  Fast and slow part together have the static dielectric constant eps_s.

An absorption is too quick for the slow part, which stays as the ground state had
made it. An excited state that lives long enough is in equilibrium with both parts.
It then emits into a ground state that finds the slow part of the excited state.
This is where the solvent's share of the Stokes shift comes from.

An excited state couples to the solvent in two ways. Its **transition density**
oscillates at the frequency of the light and polarizes the fast part only; this is
the linear-response term. Its **change of density** relative to the ground state is
permanent while the state lives and polarizes both parts; this is the
state-specific term, which dominates for charge-transfer states.

## Which scheme

| scheme | what it does | use it for |
|---|---|---|
| **solvated BSE** (`scheme-a`) | the solvent enters the screened interaction of GW and BSE; it answers the transition density and screens the electron-hole attraction | spectra of states that move little charge; the cheapest one |
| **self-consistent loop** (`scheme-b-eq`, `scheme-b-noneq`) | the excited state is solved again and again until it is consistent with the surface charges that its own relaxed density induces | the reference scheme; charge-transfer states; every method (GW-BSE, ADC(2), CC2) |
| **one-shot** (`one-shot-ss`) | the excited state is solved once in the charges of the ground state, and the solvent's answer to its change of density is added afterwards | large molecules, where the loop's cycles cost too much; test it against the loop for your kind of molecule |

The names in brackets are the values of `--solvent-scheme` on the command line.

## The self-consistent loop

At surface charges q a state has the free energy

```math
G(q) = E(q) - \tfrac{1}{2}\, q\, Q^{-1} q ,
```

with E(q) its energy in the potential of the charges and Q the response of the
continuum. G is stationary where the charges are the ones that the relaxed density
of the state induces. This is the PTED coupling of Lunkenheimer and Koehn, J. Chem.
Theory Comput. 9, 977 (2013). Absorption and emission at a fixed geometry are

```math
\begin{aligned}
\text{absorption:}\quad & G_{\mathrm{neq}}(X | S_0) - G_{\mathrm{eq}}(S_0) \\
\text{emission:}\quad & G_{\mathrm{eq}}(X) - G_{\mathrm{neq}}(S_0 | X) ,\end{aligned}
```

where $G_{\mathrm{neq}}(X | S_0)$ is the energy of the state X with the slow charges of S0
(Cammi and Mennucci, J. Chem. Phys. 110, 9877 (1999)).

The loop (`src/environments/solvation_loop.py`) knows two objects: a medium
(`reaction_field.ContinuumField`) and a **state model**, which gives the energy and
the relaxed density of a state in a given potential. State models exist for
Hartree-Fock and Kohn-Sham (`HFState`), MP2 (`MP2State`), ADC(2) (`ADC2State`) and
GW-BSE (`GWBSEState`), so one loop serves every method. `vertical_energies` runs the
four loops behind an absorption and an emission.

## The one-shot scheme

The ground state is brought to equilibrium with the solvent. One GW-BSE runs in
those charges and gives Omega. The solvent's answer to the change of density rho,
the electron's density minus the hole's, is then added:

```math
\begin{aligned}
\text{equilibrium:}\quad & G = G_0 + \Omega + \tfrac{1}{2} ( \rho | \Delta W(\varepsilon_s) | \rho ) \\
\text{absorption:}\quad & \omega = \Omega + \tfrac{1}{2} ( \rho | \Delta W(\varepsilon_\infty) | \rho ) \\
\text{emission:}\quad & \omega = \Omega + ( \rho | \Delta W(\varepsilon_s) | \rho ) - \tfrac{1}{2} ( \rho | \Delta W(\varepsilon_\infty) | \rho )\end{aligned}
```

$\Delta W$ is the static screened interaction with the solvent minus the one without it.
The molecule's own electrons therefore relax around rho and answer the solvent
through W. For this reason rho is taken from the BSE amplitudes without orbital
relaxation: with the relaxed density the relaxation would be counted twice. The
relaxation through W is not the one the loop has, so the two schemes differ even in
a weakly polar solvent, by an amount that has to be tested for each kind of
molecule.

```python
from pyscf import gto, scf

from src.Base.numerics.numerics import Numerics
from src.environments.medium import parse
from src.environments.reaction_field import ContinuumField
from src.gradients.gwbse.one_shot_solvation import one_shot
from src.gradients.gwbse.state_model import GWBSEState

mol = gto.M(atom='O 0 0 0.117; H 0 0.757 -0.469; H 0 -0.757 -0.469',
            basis='cc-pvdz', verbose=0)
field = ContinuumField.from_environment(parse('toluene').screening(mol))
numerics = Numerics(isdf={'level': 'G1'})


def make_scf(m):
    mf = scf.RHF(m).density_fit()
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-9
    return mf


ground = GWBSEState(mol, make_scf, numerics=numerics)
s1 = GWBSEState(mol, make_scf, 'singlet', numerics=numerics,
                lr_environment=field.transition_environment())
r = one_shot(ground, s1, field)
print(f"free energy of S1    {r['equilibrium']['G']:.5f} Ha")
print(f"vertical absorption  {r['vertical']['excitation'] * 27.2114:.3f} eV")
print(f"vertical emission    {r['emission'] * 27.2114:.3f} eV")
```

```text
free energy of S1    -75.71910 Ha
vertical absorption  8.506 eV
vertical emission    8.489 eV
```

`make_scf` returns a mean field that has not been run: the state model converges it
in the potential of the surface charges. `lr_environment` switches the
linear-response term on. A triplet has none, so leave it out there.

The result is a dictionary:

| entry | meaning |
|---|---|
| `omega` | the excitation energy in the ground state's charges |
| `equilibrium`, `vertical` | for the two responses: `term` (the added energy), its hole-hole, particle-particle and hole-particle parts, `excitation` (Omega plus the term), and `G` for the equilibrium |
| `emission` | the vertical emission energy at this geometry |
| `c2`, `c2_fit` (in each of the two) | the same energy without the molecule's own response, from the exact and from the fitted density; `c2_fit` minus `c2` shows what the auxiliary basis costs |
| `nearest_state` | the distance to the nearest root of the same spin |
| `flags` | what was flagged on the way |

`relaxed_density=True` adds the loop's first-order term (`c1`) and the combination
that counts the relaxation twice (`c3`), and costs about one force.

**On the direct-RPA ground state.** Give `ground='rpa'` to the excited state's model
and leave the reference's as it is. The surface charges stay those of the
reference's density, and G_0 is the reference's free energy plus the dRPA
correction, correlation and exact exchange in place of the functional's, on the
orbitals in those charges. The parts are listed under `ground`. The excitation
moves the surface charges, and the correction feels that: its change in the moved
charges is the cross term, `cross` in the result, and is part of every energy. It
takes one more mean field and one more dRPA energy, and in the force one more
reverse pass. Left out is the solvent's answer to the correction's own density. At
one geometry that piece is nearly the same for all states, and the force reports it
(`ground_polarization`). The ground state's own surface is `one_shot_ground`, a
model without a spin and with `ground='rpa'`. An excited state hands its ground
state the factorization it stands on. A model without a spin has none to hand on
and takes the interpolated factors, so beside a density-fitted state give it a
`build_chain` whose `build_ground` makes the density-fitted ground chain.

**Two states close together.** The solvent of one state couples it to another state
of the same spin. The loop would mix the two; one shot does not. The force reports
the weight of that mixing, the coupling divided by the distance in energy
(`state_mixing` in the surface's diagnostics). Above 0.3 it is flagged
`one_shot_state_mixing`: the energy then misses the mixing, and the force grows as
the gap closes. A molecule with two equal halves is the typical case, where the
solvent wants to localize the excitation on one half. Use the loop there.

**Limits.** Open shells are refused. The density-fitted factorization runs on one
rank, and for a density-fitted singlet with its linear-response term there is an
energy but neither `c1` and `c3` nor a force. The analytic Hessian is refused.

## Both schemes side by side

`examples/28_solvated_excited_states.py` compares the loop with the one-shot scheme
for S1 of formaldehyde, in the Tamm-Dancoff form, at one geometry. In the gas phase
absorption and emission are the same number there, so their difference in a solvent is
the solvent's share of the Stokes shift:

```text
medium      scheme        absorption    emission   (eV)
gas         loop               4.547       4.547
toluene     loop               4.563       4.560
            one-shot           4.549       4.544
water       loop               4.635       4.556
            one-shot           4.625       4.507
```

The two schemes agree to about 15 meV here, except for the emission in water, where the
one-shot value is 49 meV below the loop's.

## Relaxing an excited state in a solvent

`SolvatedSurface` (`src/gradients/solvated_surface.py`) makes a state in equilibrium
with its solvent a potential-energy surface with an analytic force, so every
optimizer and every property that takes a surface takes it too. It is built from
three functions of the geometry:

- `make_field(mol)` returns the continuum around the molecule;
- `make_state(mol, field)` returns the state model. A GW-BSE model fixes some
  choices at its first geometry, such as the set of explicit orbitals. At later
  geometries return `first.at(mol, make_scf, field.transition_environment())`, which
  carries them along;
- `make_ground(mol, field)` returns the ground state's model. The charges the
  excited state starts from come from it, and the one-shot and the non-equilibrium
  surface need it at every geometry.

`one_shot=True` selects the one-shot scheme, `noneq=True` the excited state in the
slow charges of the ground state; without either it is the loop at equilibrium.
`examples/29_solvated_excited_state_minimum.py` relaxes S1 of formaldehyde in
toluene, stores the walk after every step and resumes it:

```text
converged: True after 7 cycles
C=O bond: 1.2080 -> 1.2948 Angstrom
energy: -0.2616 eV from the first to the last geometry
resumed after step 2: converged True, C=O bond 1.2948 Angstrom, energy differs by 0e+00 Ha
```

The force of the loop needs only the derivative of the medium's own terms beside
the gas-phase force, because G is stationary in the charges. The one-shot free
energy is not stationary: the charges follow the ground state's density as the
atoms move. Its force solves the orbital response with the solvent's own response
in it and one more linear equation for the BSE amplitudes, all in one reverse pass
that costs about one gas-phase excited-state force
(`src/gradients/gwbse/one_shot_force.py`).

A GW-BSE state keeps one chain, its frozen choices, along the whole walk and
refreezes at the minimum as the gas-phase walks do
([Geometry optimization](geometry-optimization.md)). Each chain is built on the mean
field converged in the ground state's equilibrium charges at its geometry, so
diffuse frontier orbitals that rotate in the reaction field stay matched to it.

## From the command line

```bash
python -m src.photophysics --system formaldehyde \
    --atom 'C 0 0 -0.5296; O 0 0 0.6742; H 0 0.9429 -1.1123; H 0 -0.9429 -1.1123' \
    --basis cc-pvdz --environment toluene --solvent-scheme one-shot-ss \
    --temperature 300 --lambda-env 0.05 --nudge 0.02 --no-far-start \
    --refreeze 1 --saddle-check 0 --df-check 0 --hessian numerical --hessian-grid G1 \
    --relaxed-solvation equilibrium --span full --manifold-gaps stacked \
    --tda --scf df --grid-accuracy G1 --scf-grad-tol 1e-9 \
    --properties energies --stages s0,s1,t1 --out one_shot_toluene
```

relaxes S0, S1 and T1 in the one-shot scheme, which has these three stages only.
`--solvent-scheme scheme-b-eq` runs the loop and has all stages, the vertical
spectrum and the rates included; [Photophysics](photophysics.md#energies-in-a-solvent)
shows that command. `python -m src.photophysics solvated` takes the same energies
with ADC(2) states ([Properties](properties.md)).

## Vibrations with the slow charges held

A molecule vibrates faster than the solvent molecules turn. A vibration therefore
sees the slow charges held where they are at the minimum, while a geometry
optimization lets them follow. This gives two Hessians, and both have their use:
see [Vibrations](vibrations.md#in-a-solvent).
`SolvatedSurface.held_slow()` returns the surface with the slow charges held, each
riding with the atom whose sphere it sits on.

## Settings of the loop

`Numerics(solvent={...})`:

| field | default | meaning |
|---|---|---|
| `loop_tol_q` | 1e-7 e | the loop stops when the largest change of an induced charge is below this |
| `loop_tol_energy` | 1e-8 Ha | and the change of the free energy G is below this |
| `loop_max_cycle` | 30 | cycles of a loop; one that runs out keeps its last cycle, warns (`SolvationNotConverged`) and is flagged |
| `loop_force_fraction` | `None` | a walk's loop stops at the first cycle whose estimated force error is below this fraction of the gradient |
| `loop_multi_start` | `False` | run an equilibrium loop from every start the caller has and keep the lowest converged G |
| `loop_density` | `'relaxed'` | the density an excited state's charges are built on; `'unrelaxed'` serves energy-only loops and is refused for a loop that feeds a force |
| `loop_qp_branch` | `'refit'` | the quasiparticle roots after a refreeze: `'refit'` picks each by pole strength, `'carried'` follows the previous root by energy (energy-only loops) |

**Two solutions.** The loop can have two solutions for one state, for example when
a charge-transfer state lies close to a local one: each is the lowest state in its
own charges, and the start decides which one the loop finds. `loop_multi_start`
tries several starts. The staged command line does so for the triplet
([Photophysics](photophysics.md#solvent)).

**Restart.** A loop writes a checkpoint after every cycle when it is given a path
(`checkpoint=`) and resumes from it, also after its state model rebuilt its surface
in the loop. The staged command line keeps one per loop, so a run stopped inside
its vertical energies resumes the loop it stopped in.

## References

- Duchemin, Jacquemin and Blase, J. Chem. Phys. 144, 164106 (2016): the continuum in
  the screened interaction.
- Duchemin, Guido, Jacquemin and Blase, Chem. Sci. 9, 4430 (2018): the solvated BSE.
- Lunkenheimer and Koehn, J. Chem. Theory Comput. 9, 977 (2013): the coupling to a
  self-consistent density.
- Cammi and Mennucci, J. Chem. Phys. 110, 9877 (1999): the partition into fast and
  slow charges.
