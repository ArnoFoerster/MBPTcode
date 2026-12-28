# Environments: solvent, dispersion, polarizable embedding

**Solvent** — polarizable-continuum screening in the style of Duchemin,
Jacquemin and Blase, [J. Chem. Phys. 144, 164106 (2016)](https://doi.org/10.1063/1.4946778).
Non-equilibrium solvation is two dielectric constants and needs both: the
ground state relaxes inside PCM(ε_static), since the solvent nuclei have had
time to reorient around it, and only the *response* is optical. One
`SolventScreening` carries both — `env.mean_field(mol, factory, numerics)` applies the
first, `attach_environment(mf, env)` the second, which substitutes v → v + ṽ
at the integral chokepoints. A continuum without `eps_static` models only the
optical response around a bare ground state; `env.mean_field` refuses it
unless that limit is declared (`frozen_polarization=True`).

**Any medium, one cavity.** A run names its medium once
(`src.environments.medium`): a solvent of pyscf's SMD table by name, or any
other dielectric, a host film for instance, by its static constant and n²,
both required. The cavity is one named convention for every method and every
part of the run, the ground-state SCF, the linear-response term, the
state-specific loop and the forces: `bondi-1.2` (modified Bondi radii × 1.2,
pyscf's and Q-Chem's default, and the default here), `uff-1.1` (UFF radii ×
1.1, Gaussian's) or `cosmo` (the COSMO-optimized radii of Klamt et al.,
unscaled, which refuses an element it has no radius for). Records and resume
keys carry both constants and the convention.

```python
from pyscf import gto
from src.environments.medium import parse

mol = gto.M(atom='O 0 0 0; H 0 .757 .587; H 0 -.757 .587', basis='cc-pvdz')
medium = parse('eps=5.0,n2=2.89,label=film', cavity='uff-1.1')
env = medium.screening(mol)        # the SolventScreening every loop reads
print(medium.record())
```

The command-line drivers take the same spec: `--environment` of
`python -m src.photophysics solvated` and of the vertical ADC(2) driver,
each with `--cavity`.

Inside GW the reaction field is then Duchemin, Guido, Jacquemin and Blase,
Chem. Sci. 9, 4430 (2018), Eq. (18): the
self-polarization of the orbital carrying the added charge in the *screened*
reaction field, on every route — the contour-deformation, Laplace and
sum-over-poles continuations of the space-time route included — with Σ itself
screened by the bare interaction; screening Σ dynamically as well counts the
same polarization twice. The shift is added to each G0W0 quasiparticle energy
whole, after the quasiparticle equation is solved; inside the equation the
self-energy would scale it down by the pole strength Z. The
static COHSEX operator remains the fallback for the routes that never form W
(ADC); the two differ by 0.39 eV of quasiparticle gap on water in water. An
unrestricted reference takes Eq. (18) too, per spin orbital against the one W
of both spins.

A quasiparticle level in a continuum is vertical: the added charge polarizes
the optical response only. `calc_qp_energy(..., equilibrium=True)` adds the
solvent's relaxation around the charged state on every route,
Eq18_p(ε_s) − Eq18_p(ε∞) on one cavity, so E^(N∓1) = E_0 ∓ ε_p is the ion in
equilibrium with its solvent; `ChargedExcitation(..., equilibrium=True)` does
the same on the charged surfaces, with its analytic gradient, and
`vibronic.reorganization_four_point` turns the vertical and equilibrium
surfaces into the outer-sphere λ_s beside the four-point inner one.

A neutral excited state that lives long enough to relax (an emitting
minimum, either end of an adiabatic gap) also lets the solvent nuclei
reorient around its own density. `equilibrium_environment(env)` returns the
continuum such a state stands in. By default it is split: the parts of the
response built from orbital densities (the Eq. (18) shift and the direct
screened attraction) relax at ε_static, while the exchange term, built from
the transition density, stays at ε∞ because the slow polarization cannot
follow an oscillating density. `equilibrium_environment(env, 'full')` puts the
whole response at ε_static instead, the convention of equilibrium LR-PCM
geometry optimizations. In both modes the ground state stays in
PCM(ε_static), a direct-RPA correlation energy keeps reading the electronic
response at ε∞, and the force needs no extra input:

```python
from pyscf import gto

from src.Base.declaration import GroundState
from src.environments.environment import equilibrium_environment
from src.environments.solvent_screening import SolventScreening
from src.properties.excitations import SurfaceSpec

mol = gto.M(atom='O 0 0 0.117; H 0 0.757 -0.468; H 0 -0.757 -0.468',
            basis='cc-pvdz')
env = SolventScreening(mol, solvent='dichloromethane')
relaxed = equilibrium_environment(env)      # split: the default
spec = SurfaceSpec(GroundState('dft', 'pbe0'), environment=relaxed)
```

**State-specific solvation** — the linear-response treatment above lets the
solvent answer the transition density of an excitation. A state that lives
long enough also polarizes the solvent through the change of its own density.
`solvent_scheme(env, 'classical-ss')` (scheme B) adds that term classically,
E_SS = ½ ΔV·Q·ΔV of the excitation's orbital-relaxed density difference, on
top of the bare-interaction response, vertical or at equilibrium; every
vertical and emission record carries omega, E_SS and their sum.

The full self-consistent treatment is the solvation loop
(`src/environments/solvation_loop.py`). It knows two objects and nothing
else: a medium (`reaction_field.ContinuumField`, a PCM cavity answering at
ε_static and ε∞) and a state model, which gives the state's energy in a
given external potential and its orbital-relaxed density. The loop
equilibrates the surface charges with that density and reports the free
energy G; with the slow charges of another state held, it gives the
non-equilibrium energy of an absorption or emission. State models exist for
Hartree-Fock and Kohn-Sham (`HFState`), MP2 (`MP2State`), ADC(2)
(`ADC2State`) and GW-BSE (`GWBSEState`), so the same loop serves every
method. A loop writes a checkpoint after every cycle and resumes from it,
also after its state model rebuilt its surface in the loop; the photophysics
driver keeps one per loop of a stage, so a run stopped inside its vertical
energies resumes the loop it stopped in. A loop that runs out of cycles
keeps its last cycle, warns (`SolvationNotConverged`) and is flagged.

**One-shot state-specific solvation.** The loop solves the excited state again
in every cycle. `one_shot` (`src/gradients/gwbse/one_shot_solvation.py`,
scheme name `one-shot-ss`) solves it once: the ground state is brought to
equilibrium with the solvent, one GW-BSE runs in those charges, and the
solvent's answer to the excitation's change of density is added afterwards,

G = G_0 + Ω + ½ (ρ|ΔW(ε_static)|ρ) in equilibrium, and Ω + ½ (ρ|ΔW(ε∞)|ρ) for
the vertical absorption.

ρ is the density of the electron minus that of the hole, taken from the BSE
amplitudes without orbital relaxation. ΔW is the static screened interaction
with the solvent minus the one without it, so the molecule's own electrons
relax and answer the solvent through W. For this reason the relaxed density
must not be used with ΔW: it would count the relaxation twice. The relaxation
in W is not the one of the loop's density, so the two differ even in a weakly
polar solvent, by an amount that has to be tested for each kind of molecule.
The result holds the term, its hole-hole, particle-particle and hole-particle
parts, and the same energy without the molecule's response (`c2`), also from
the fitted density (`c2_fit`): the term reads the density through the
auxiliary basis, and `c2_fit` minus `c2` shows what that costs;
`relaxed_density=True` adds the loop's first-order term (`c1`) and the
combination that counts the relaxation twice (`c3`), and costs about one force.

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
print(r['equilibrium']['G'], r['vertical']['excitation'])
```

A triplet takes no `lr_environment`. Both factorizations serve it, the
density-fitted one on one rank; a density-fitted singlet with its
linear-response term gives the energy but neither `c1` and `c3` nor a force.
Open shells are refused.

The ground state can be the direct-RPA one: give `ground='rpa'` to the excited
state's model and leave the reference's as it is. The surface charges stay those
of the reference's density, and G_0 is the reference's free energy plus the dRPA
correction (correlation, and exact exchange in place of the functional's) on the
orbitals in those charges. The result lists the parts under `ground`. The
excitation moves the surface charges, and the correction feels that: its change
in the moved charges is the cross term, `cross` in the result, and is part of
every energy. It takes one more mean field and one more dRPA energy, and in the
force one more reverse pass. Left out is the solvent's answer to the
correction's own density, half of its potential times the charges it induces.
At one geometry that piece is nearly the same for all states, and the force
reports it (`ground_polarization` in the surface's diagnostics). The same
G_0 is the ground state's own surface (`one_shot_ground`, a model without a spin
and with `ground='rpa'`). An excited state hands its ground state the
factorization it stands on. A model without a spin has none to hand on and takes
the interpolated factors, so beside a density-fitted state give it a
`build_chain` whose `build_ground` makes the density-fitted ground chain.

The force (`src/gradients/gwbse/one_shot_force.py`) is the derivative of G.
The ground state's part is stationary in the surface charges and in the
orbitals. The rest, Ω plus the solvent term, is not: the charges follow the
ground state's density as the atoms move, so the orbital response is solved
with the solvent's own response in its kernel, and the solvent term also pulls
on the BSE amplitudes, whose response adds one linear equation. All of it goes
through one reverse pass, which costs about one gas-phase excited-state force.
`SolvatedSurface(..., one_shot=True, make_ground=...)` is the surface a walk
relaxes, and `python -m src.photophysics --solvent-scheme one-shot-ss --stages
s0,s1,t1` runs the walks of a molecule.

Two excited states of one spin that come close need care. The solvent of one
state couples it to the other, and the loop would mix them; one shot does not.
The force reports the weight of that mixing, the coupling divided by the
distance in energy (`state_mixing` in the surface's diagnostics). A weight
above 0.3 is flagged `one_shot_state_mixing`: the energy then misses the
mixing and the force grows as the gap closes. In a molecule with two equal
halves whose excitations are nearly degenerate, this is the case where the
solvent wants to localize the excitation on one half. Use the loop there.

Each state model also gives its nuclear force in the fixed field, so
`SolvatedSurface` (`src/gradients/solvated_surface.py`) makes an
equilibrium-solvated state a surface that `optimize.relax` can walk: the
solvated S1 and T1 minima of an emitter, and with them solvated emission and
adiabatic energies. A GW-BSE state keeps one excited-state chain along the
whole walk and refreezes at the minimum as the gas-phase walks do
([properties](properties.md)). Each chain, a vertical energy's too, is built
on the mean field converged in the ground state's equilibrium charges at its
geometry: the chain fixes its orbital conventions there, and diffuse frontier
orbitals that rotate in the reaction field stay matched to them. The force reads the relaxed density the loop
already converged, and a GW-BSE state model asked again at the same geometry
and field returns its stored answer instead of solving again. `python -m
src.photophysics` with `--solvent-scheme scheme-b-eq` runs all of this for one
molecule ([photophysics](photophysics.md#energies-in-a-solvent)); `python -m
src.photophysics solvated` takes the same energies with ADC(2) states
([properties](properties.md)).

An explicit polarizable first shell inside the continuum is
`ContinuumWithSites(SolventScreening(mol, ..., cavity_atoms=shell),
PolarizableSites(...))`: the cavity encloses the solute and the shell for the
ground state's PCM and the optical response alike, and the surface charges
and the induced dipoles polarize each other in one linear problem, folded into
one kernel and so one Eq. (18) shift. Energies only; its force is refused.
See `examples/13_solvated_gw_bse.py`.

Both halves of the reaction field's nuclear derivative are analytic —
`aux_kernel_adjoint` for the dressed metric, `static_self_energy_adjoint` for
the static term — on the bilinear cavity derivative of `pcm_derivatives.py`;
a solvated excitation gradient reproduces finite differences at the same
8e-8-relative floor as the gas-phase chain.

**Empirical dispersion** — a semi-classical -C6/R^6 correction (D3/D4, via
pyscf's own `xc='pbe0-d4'`-style functional names) for a hybrid, which has no
long-range correlation of its own. It is a function of the nuclear
coordinates alone, so it moves the surface without moving the spectrum: every
orbital, and therefore every excitation energy, is bitwise unchanged by it.
It must never sit under a direct-RPA ground state, whose correlation energy
already contains dispersion, nor be added twice to a functional (r2SCAN-3c,
wB97X-V, ...) that already carries a correction of its own — both are refused
rather than silently double-counted.

**Polarizable embedding** — classical QM/MMPol, in the style of Li, D'Avino,
Duchemin, Beljonne and Blase,
[Phys. Rev. B 97, 035108 (2018)](https://doi.org/10.1103/PhysRevB.97.035108).
A site's induced dipole couples to every other site's,
`mu = (alpha^-1 - T)^-1 E`, giving the classical response matrix B that
dresses the interaction exactly as the PCM continuum's v -> v + ṽ does, field
(dipole) response in place of charge (surface) response. `PolarizableSites`
builds B from a hand-rolled, isotropic, uniformly Thole-damped coupling;
`cppe_interface.py` sources it instead from a real force-field potential file
(PyFraME, DALTON's PE library) through [cppe](https://github.com/maxscheurer/cppe),
with per-atom anisotropic tensors and 1-2/1-3 exclusions. `composite_environment.py`
carries permanent charges and polarizable sites as ONE environment with
neither channel leaking into the other's: permanent multipoles reach the
mean field and contribute nothing to the reaction-field kernel, sites screen
and leave the ground state alone — the split the paper's Sec. II A and II D
draw.

## Choosing the medium and its settings

**The spec string.** `src.environments.medium.parse(spec, cavity=...)` and
the `--environment` options of the command-line drivers read one grammar:

| spec | meaning |
|---|---|
| `gas` | no medium (`parse` returns `None`) |
| `toluene` | a solvent of pyscf's SMD table, which supplies the static constant and n² |
| `eps=5.0,n2=2.89` | both constants, static dielectric constant and refractive index squared (a medium with only one of them is refused) |
| `eps=5.0,n2=2.89,label=film` | the same, with a name for the records |
| `N2:EPS` | both constants, n² first, static constant second |
| `toluene,cavity=uff-1.1` | any of these on a named cavity convention |

The cavity conventions are `bondi-1.2` (the default), `uff-1.1` and
`cosmo`. A `Medium` gives `screening(mol)` (the environment the run carries)
and `record()` (what a record and a resume key keep of it).

**Point charges.** `PointCharges(coords, charges, unit='Angstrom')` in
`src.environments.environment` are fixed classical charges. They enter the
mean field's core Hamiltonian and the nuclear repulsion, screen nothing, and
do not move with the quantum atoms. The analytic Hessian refuses a mean field with point charges
(its second derivative would miss what the first derivative sees).

```python
from pyscf import gto, scf

from src.Base.numerics.numerics import Numerics
from src.environments.environment import PointCharges

mol = gto.M(atom='O 0 0 0.117; H 0 0.757 -0.469; H 0 -0.757 -0.469',
            basis='cc-pvdz', verbose=0)
env = PointCharges([[0.0, 0.0, 4.0]], [-0.5])          # one charge, Angstrom
mf = env.mean_field(mol, lambda m: scf.RHF(m).density_fit().run(), Numerics())
print(mf.e_tot)
```

**Solvent settings** (`Numerics(solvent=...)`):

| field | default | meaning |
|---|---|---|
| `cavity_scale`, `discretization`, `reaction_field` | `None` | take the environment's own |
| `fold` | `False` | fold the reaction field into the correlation energy |
| `loop_tol_q` | 1e-7 e | the loop stops when the largest change of an induced charge is below this |
| `loop_tol_energy` | 1e-8 Ha | and the change of the free energy G is below this |
| `loop_max_cycle` | 30 | cycles of a state-specific loop; a loop that runs out warns and is flagged |
| `loop_force_fraction` | `None` | a walk's loop stops at the first cycle whose estimated force error is below this fraction of the gradient |
| `loop_multi_start` | `False` | run an equilibrium loop from every start the caller has and keep the lowest converged G |
| `loop_density` | `'relaxed'` | the density an excited state's charges are built on; `'unrelaxed'` serves energy-only loops and is refused for a loop that feeds a force |
| `loop_qp_branch` | `'refit'` | the quasiparticle roots after a refreeze: `'refit'` picks each by pole strength, `'carried'` follows the previous root by energy (energy-only loops) |

**Scheme names in Python.** `solvent_scheme(env, scheme, ss_density=...,
ss_equilibrium=False)` in `src.environments.environment` has no default for
`scheme`, because the two are different physics: `'duchemin'` is the
solvated BSE of Duchemin et al. as it stands (the split equilibrium), and
`'classical-ss'` is scheme B, with the classical state-specific term of the
`'relaxed'` or `'unrelaxed'` density difference, vertical or at equilibrium.
The gas phase comes back unchanged; scheme B needs a continuum with a static
constant and the non-equilibrium continuum as its argument. The staged
command line names the same choices as `--solvent-scheme`
([Photophysics](photophysics.md#solvent)).
