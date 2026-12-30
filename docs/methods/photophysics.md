# Photophysics of an emitter: walks, solvation and rates

This page explains what `python -m src.photophysics` computes and which
choices select it. [Potential-energy surfaces and
properties](properties.md) describes the single quantities (spin-orbit
couplings, Herzberg-Teller terms, band shapes, the rate formulas); this page
follows them through one run.

## The stages of a run

A run is a sequence of stages. Each writes one record into the output
directory (`--out`), and a relaunch with the same declaration reuses every
record that exists. A relaunch under another declaration (another basis,
another grid, another commit of the settings) is refused.

| stage | what it does |
|---|---|
| `s0` | relaxes the ground state to its minimum R0 (`--r0 input` keeps the input geometry as it is) |
| `hess` | the S0 Hessian at R0 and its normal modes (`--hessian analytic`, `analytic-df`, `numerical` or `external`) |
| `vert` | one shared evaluation at R0: singlet and triplet spectra, oscillator strengths, the spin-orbit table |
| `s1` | the S1 walk from R0, then one evaluation at its minimum |
| `t1` | the T1 walk from the S1 minimum (`--t1-start s1`, the default), from R0 (`r0`) or from a far start (`far`) |
| `vib` | the promoting-mode derivatives of the spin-orbit element (the `uisc` rate model only) |
| `rate` | the rate table from the records |
| `hess_s1`, `hess_t1` | the analytic Hessians of S1 and T1 at their minima ([Vibrations](vibrations.md)); they run only when named |
| `point` | the energies of the states named by `--point-states` at one geometry (R0, or the input with `--r0 input`) in a `scheme-b` solvent, each in equilibrium with it; runs only when named |

`--stages s0,hess,vert` runs a subset. `--dry-run` builds the run and makes
every early refusal (the memory a rank needs, options that exclude one
another) and returns before the first SCF, which makes it a capability check
for a job. Under `srun`, `--distribute` spreads each
stage over the MPI ranks ([Threads, MPI and GPUs](../parallel.md)).

Every choice that changes the physics is a required option with no default,
so that a run cannot take one without naming it: `--temperature`,
`--lambda-env`, `--nudge`, `--far-start` or `--no-far-start`, `--refreeze`,
`--saddle-check`, `--df-check`, `--hessian`, `--relaxed-solvation`, `--span`,
`--manifold-gaps`. The numerical settings default to the production chain's;
`--help` names each default.

The smallest run is formaldehyde in the gas phase on one machine; the
complete command is in
[Photophysics from the command line](properties.md).

## Geometry walks

An excited-state walk relaxes the geometry on the surface of one state. The
surface is the BSE@GW (or ADC(2)) energy of the state, with an analytic force
([Analytic nuclear gradients](gradients.md)); [Geometry
optimization](geometry-optimization.md) explains the walk for Python callers. The optimizer is geomeTRIC in
internal coordinates when it is installed, and a trust-region walk in
Cartesian coordinates otherwise; `--engine auto|geometric|cartesian` names
one. The record says which optimizer produced the geometry.

Four settings shape a walk.

- **Nudge** (`--nudge`, Bohr). The excited-state surface is invariant to a
  rigid motion of the molecule, so a walk that starts exactly on a symmetric
  geometry stays on the symmetric subspace and can end on a saddle point.
  The walk therefore starts displaced by a seeded displacement whose largest
  atomic component is the nudge, in Bohr; 0.02 is the value of the examples.
  Refreeze passes are not nudged.
- **Far start** (`--far-start XYZ`, or `--no-far-start`). The S1 walk can start
  from a geometry other than R0, for example a twisted conformer. The chain is
  then built at that start, and its orbital conventions are its own.
- **Refreeze** (`--refreeze 1`). The state is followed through the walk by
  orbital conventions (phases and the identity of near-degenerate orbitals)
  frozen at the start. Far from the start they stop describing the orbitals.
  With refreeze on, the conventions are rebuilt at the minimum, and the walk
  goes again while the rebuild moves the energy by more than 3 meV, at most
  four passes. A drift that remains above 3 meV is warned about and flagged
  `refreeze_not_converged`.
- **Saddle check** (`--saddle-check 1`). After a walk converges, the Hessian
  of the state at the minimum is taken by finite differences of the analytic
  force. A negative eigenvalue starts an escape walk along it, so that a
  minimum is a minimum and not a saddle. `--s0-saddle-check` does the same for
  the ground state at the end of the `s0` stage, before any other stage uses
  R0. Without it, only the `hess` stage tells you that R0 is a saddle (flag
  `hess_imaginary_at_r0`), and the run stays on it.

The walk's limits are in `Numerics(walk=...)`: `max_cycle` (50 steps),
`trust` (0.1 Bohr to start), `trust_max` (0.5 Bohr) and `trust_min`
(0.002 Bohr). A walk that ran out of steps while still descending is flagged
`walk_budget_exhausted_descending`, and a relaunch continues it from its
checkpoint with a fresh budget. A walk that did not converge is walked again
on a relaunch, and the records built on it are set aside.

Which quasiparticle roots the walk follows is the walk recipe described under
[Quasiparticle schemes](quasiparticle-schemes.md): the pole
model for the residues, the admitted set of orbitals, the quasiparticle
Hamiltonian with its switched pairs, and refreeze on. Any stage beyond the
single points (`s0`, `vert`) takes the recipe unless the run names
`--recipe none`.

## Solvent

`--environment gas` or a solvent name (`toluene`, ...) sets the medium.
`--solvent-scheme` names how the states are solvated, one way for every stage:

| scheme | what the states see |
|---|---|
| `scheme-a` | the linear-response (solvated BSE) screening of Duchemin et al.; the solvent answers the transition density |
| `scheme-b-eq` | every state, S0 included, self-consistent with its own orbital-relaxed density in the continuum; each excited minimum carries the solvent relaxed around it |
| `scheme-b-noneq` | the same states, with the slow part of the solvent left as the ground state had it |
| `one-shot-ss` | S0 as in `scheme-b-eq`; an excited state is solved once in the surface charges of S0, and the solvent's answer to its change of density is added through the screened interaction. With `--ground rpa` the charges are those of the Kohn-Sham or Hartree-Fock density. Stages `s0`, `s1` and `t1` only |

Each scheme-B name also exists with a `-bare` suffix, which leaves out the
singlets' linear response. In a continuum the option is required.

Under scheme B each state has a free energy G(q) = E(q) - 1/2 q Q^-1 q of
its energy E in the surface charges q. This is the PTED coupling of
Lunkenheimer and Koehn (J. Chem. Theory Comput. 9, 977 (2013)). It is
stationary where the charges answer the relaxed density, so a nuclear force
adds only the derivative of the medium's own terms. The fast (optical) and
slow (orbital and nuclear) parts of the response follow the Marcus partition:

```math
\begin{aligned}
\text{absorption:}\quad & G_{\mathrm{neq}}(X | S_0) - G_{\mathrm{eq}}(S_0) && \text{at the } S_0 \text{ minimum} \\
\text{emission:}\quad & G_{\mathrm{eq}}(X) - G_{\mathrm{neq}}(S_0 | X) && \text{at the } X \text{ minimum}\end{aligned}
```

(Cammi and Mennucci, J. Chem. Phys. 110, 9877 (1999)). Adiabatic energies
are differences of $G_{\mathrm{eq}}$, each at its own minimum.

The loop can have two solutions for one state, for example when a charge-transfer
state lies close to a local one: each is lowest in its own charges, and the
start decides which one the loop finds. With `--loop-starts multi`, the
default, the triplet's loop at R0 runs from S0's charges and from S1's, and
the lower free energy is kept. If that is a different solution from the one
S0's charges lead to, the T1 walk starts from the kept charges, stays on that
solution when it refreezes, and its record is flagged
`walk_start_non_default`. A T1 walk that ran before the vertical started from
S0's charges; its stored record is used as it is and flagged
`walk_start_upper_solution` if the vertical then finds a lower solution. The
loop, its state models and the one-shot scheme are described in [Excited states in a
solvent](solvated-excited-states.md). Loop settings
(`--loop-tol-q`, `--loop-tol-energy`, `--loop-density`, `--loop-qp-branch`,
`--loop-starts`) default to the production values.

`--relaxed-solvation equilibrium` or `nonequilibrium` says where the relaxed
states and their walks stand in a continuum. The vertical stage is
non-equilibrium either way. Under scheme B the value has to agree with the
scheme (`scheme-b-eq` and `one-shot-ss` are `equilibrium`, `scheme-b-noneq` is
`nonequilibrium`), and a run that disagrees is refused.

## Adiabatic energies without a rate table

When the `t1` stage ends, its record (`t1.json`) takes the field `adiabatic`:
the adiabatic S1 and T1 energies against the ground state at R0, and their
difference dE_ST, in eV and without zero-point energies. They are the numbers
the rate table reports, so a run with `--properties energies`, which has no
rate table, has them too. `adiabatic.flags` lists, for each number, the
numerical flags of the stages it was computed from. Under `--r0 input` the
ground state is taken at the input geometry (`adiabatic.r0` is `input`), so the
S1 and T1 energies are not measured from a minimum. A number is `null` when a
stage it needs is missing from the store: `vert` for the S1 and T1 energies,
`s1` for the S1 energy and dE_ST.

```bash
python -m src.photophysics --system formaldehyde \
    --atom 'C 0 0 -0.5296; O 0 0 0.6742; H 0 0.9429 -1.1123; H 0 -0.9429 -1.1123' \
    --basis cc-pvdz --environment gas --grid-accuracy G1 --scf-grid GH \
    --temperature 300 --lambda-env 0.05 \
    --nudge 0.02 --no-far-start --refreeze 1 --saddle-check 1 --df-check 0 \
    --hessian analytic --relaxed-solvation equilibrium --span full \
    --manifold-gaps stacked --properties energies --s0-saddle-check \
    --stages s0,vert,s1,t1 --out adiabatic_only
```

## Energies in a solvent

The same four stages give the absorption, emission and adiabatic energies of
S1 and T1 in a solvent, every state self-consistent with its own charges:

```bash
python -m src.photophysics --system formaldehyde \
    --atom 'C 0 0 -0.5296; O 0 0 0.6742; H 0 0.9429 -1.1123; H 0 -0.9429 -1.1123' \
    --basis cc-pvdz --environment toluene --solvent-scheme scheme-b-eq \
    --temperature 300 --lambda-env 0.05 --nudge 0.02 --no-far-start \
    --refreeze 1 --saddle-check 1 --df-check 0 --hessian numerical --hessian-grid G1 \
    --relaxed-solvation equilibrium --span full --manifold-gaps stacked \
    --tda --scf df --grid-accuracy G1 --scf-grad-tol 1e-9 \
    --properties energies --s0-saddle-check --stages s0,vert,s1,t1 \
    --out toluene_energies
```

`vert.json` holds `absorption_eV`, `s1.json` and `t1.json` hold
`emission_eV`, and `t1.json` holds `adiabatic`. One run takes one environment,
so a comparison with the gas phase is two runs, the second with
`--environment gas` and no `--solvent-scheme`.

`python -m src.photophysics solvated` computes these energies with ADC(2)
states, gas phase and solvent in one JSON record ([Potential-energy surfaces
and properties](properties.md)). Its defaults are its own. It stands on
density-fitted Hartree-Fock and takes the lowest root of each spin at every
geometry. The stages stand on the functional `--reference` names
(lrc-wPBEh), solve the full BSE unless `--tda` is given, converge the mean
field with ISDF exchange unless `--scf df` is given, and follow a state by its
overlap with the step before; `--track index` takes the lowest root here too.

## The rate table

The rate stage reads three geometries (R0, the S1 minimum and the T1 minimum)
and the S0 modes, all from one method, and writes one record, `rate.json`, in the
store:

| channel | model |
|---|---|
| S1 -> T1 and T1 -> S1 (ISC, RISC) | golden rule with Franck-Condon densities; spin-orbit element in the Condon approximation plus its derivative along each S0 mode (Herzberg-Teller); a Marcus-Levich-Jortner density for the classical part of the environment (`--lambda-env`) |
| channel through T2 | the same, with T2 in the thermal manifold |
| S1 -> S0 (IC) | derivative coupling between S0 and S1 along each mode |
| radiative S1 -> S0 | Einstein coefficient from the oscillator strength, vibronic when the state borrows intensity |
| T1 -> S0 | spin-orbit coupling to S0, Condon |

The temperature is `--temperature` in Kelvin. `--manifold-gaps` sets where
the states of the thermal manifold sit: `stacked` puts each state at its
spin's adiabatic energy plus its vertical splitting; `adiabatic` puts each
state at its own minimum (S1 and T1 only). Every Franck-Condon sum is taken
on the S0 modes with each state displaced along them, in curvilinear
(internal) coordinates so that a rotated methyl group does not show up as a
fake displacement of the C-H stretches. The record's `bath` field says so.

A method that lacks an ingredient loses the channel that needs it, by name,
in `refused_channels`: no spin-orbit table means no crossing, no
spin-orbit derivative means Condon only, no transition dipole means no
radiative rate, no derivative coupling means no internal conversion.
Numerical events of any stage (an unconverged walk, an SCF stopped short, a
failed ISDF-versus-DF check) are gathered under `numerical_flags` in the
table, so every rate built on a flagged step says so
([Warnings, flags and refusals](../warnings.md)).

`--rate-model uisc` runs the protocol of Samanta, Kim, Coropceanu and
Bredas (J. Am. Chem. Soc. 139, 4042 (2017)) beside the TADF table: a
Marcus rate with the reorganization energy scanned, then in turn the
computed reorganization energy, the Huang-Rhys factor, every mode explicit,
and the spin-vibronic term. It adds the `vib` stage, which differentiates
the spin-orbit element along the `--uisc-modes` (12) ground-state modes of
largest Huang-Rhys weight by displacements of `--uisc-dq`.

## The S0 Hessian

`--hessian` names where the S0 Hessian comes from:

| route | what it is | restrictions |
|---|---|---|
| `analytic` | the analytic Hessian of the declared ground state, on the surface R0 was relaxed on (`--ground rpa` or `dft`) | gas phase or a `scheme-b` solvent; reference an LDA, GGA, hybrid or Hartree-Fock functional (no meta-GGA or VV10) |
| `analytic-df` | pyscf's analytic Hessian of a density-fitted twin of the mean field | `--ground dft` only |
| `numerical` | central differences of the declared ground state's force; `--hessian-grid` (required) names the grid level of the displaced forces (with `--ground rpa` in a `scheme-b` solvent they stay on the run's grid, and another one is answered with a warning) | any ground state and medium |
| `external` | an ORCA `.hess` file (`--hessian-file`) | see below |

The default ground state is `rpa`, so `--hessian analytic-df` needs
`--ground dft` beside it; with the default ground state take `analytic`
(gas phase or `scheme-b`) or `numerical` (any medium). A combination the ground state or
medium cannot take is refused when the run is declared, before any SCF.

In a `scheme-b` solvent the `analytic` and `numerical` routes give two
Hessians. The rates take the vibrations in the solvent's fast response: a
molecule vibrates faster than the solvent molecules turn, so the slow part of
the solvent's charges stays fixed at its values at the minimum, and each
charge moves with the atom whose sphere it sits on. This is the record's
`hess`. The second one lets every charge follow the atoms
(`hess_equilibrium`); it tells whether the point is a minimum. The solvent's
slow reorganization enters the rates apart, as the classical broadening.
A Hessian from a file or from another route in a solvent is flagged
`hess_solvent_follows`.

## Choosing the surface

| option | choices | default |
|---|---|---|
| `--ground` | `dft` (the mean field's energy), `rpa` (E_HF + E_c^dRPA) | `rpa` |
| `--scf` | `isdf` (ISDF-J/K mean field), `df` | `isdf` |
| `--realization` | `isdf`, `df`, `df_tau` | `isdf` |
| `--residues` | `sop`, `explicit`, `pade`, `linearized`, `static` ([Quasiparticle schemes](quasiparticle-schemes.md)) | `sop` |
| `--tda` | Tamm-Dancoff BSE | full BSE |
| `--qp-states` | `admitted`, `valence`, `all`, `adaptive` | `adaptive` |
| `--track` | how the state is followed: `overlap`, `anchor`, `index` | `overlap` |
| `--grid-accuracy` | the ISDF grid level, for example `G1`, `G2`, `G3` | none: required |

The default reference functional is LRC-wPBEh (`--reference`), with the
exchange-correlation grid at pyscf level 4 (`--xc-grid`).

## Other programs' Hessians

`--hessian external --hessian-file s0.hess` takes the S0 Hessian from an ORCA
`.hess` file computed at the geometry in `s0.xyz`; the run refuses a file
whose geometry is not R0's. With `--duschinsky-hessians` the table also gives
rates on Duschinsky baths built from ORCA Hessians of S0, S1 and T1
([Potential-energy surfaces and properties](properties.md)).

## One method beside another: the vertical command

For a single geometry the vertical energies need no walk:

```bash
python -m src.photophysics --system formaldehyde \
    --atom 'C 0 0 -0.5296; O 0 0 0.6742; H 0 0.9429 -1.1123; H 0 -0.9429 -1.1123' \
    --basis cc-pvdz --environment gas --grid-accuracy G1 --scf-grid GH \
    --temperature 300 --lambda-env 0.05 \
    --nudge 0.02 --no-far-start --refreeze 0 --saddle-check 0 --df-check 0 \
    --hessian analytic --relaxed-solvation equilibrium --span full \
    --manifold-gaps stacked --r0 input --stages s0,vert --out vertical_only
```

`--r0 input` takes the input geometry as R0 without relaxing it, and
`--stages s0,vert` stops after the vertical spectrum. The record in
`vertical_only/formaldehyde/gas/` holds the singlet and triplet energies, the
oscillator strengths and the spin-orbit table.

For absorption, emission and adiabatic energies with ADC(2) in place of
BSE@GW, use `python -m src.photophysics solvated`
([Energies in a solvent](#energies-in-a-solvent)).
