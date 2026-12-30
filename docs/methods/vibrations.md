# Vibrations: Hessians, infrared spectra and circular dichroism

The Hessian is the matrix of second derivatives of the energy with respect to the
positions of the nuclei. Weighted with the masses, its eigenvalues are the squares of
the harmonic frequencies and its eigenvectors the normal modes. You need it to test
whether a geometry is a minimum, for zero-point energies, for the vibrational
structure of absorption and emission bands and for rates.

This page covers Hessians in the gas phase and in a solvent, infrared intensities,
and vibrational circular dichroism (VCD).

## Two routes to a Hessian

`surface_hessian(surface, mol, route=...)` in `src.properties.hessian` returns the
Hessian, an array of shape (atoms, atoms, 3, 3) in Ha/Bohr², of any surface.

| `route` | what it does | cost | covers |
|---|---|---|---|
| `'analytic'` | the exact second derivative | one response equation per nuclear coordinate | mean field, direct-RPA ground state, BSE@GW singlets and triplets on the pole model; gas phase, and a solvent in the self-consistent loop |
| `'numerical'` (default) | central differences of the analytic force | six forces per atom, independent of each other | every surface with a force |

Take the analytic route where it is offered. It has no step length to choose and no
noise from a difference. The numerical route covers everything else, and its forces
can be spread over many processes.

The analytic route needs a closed-shell reference that is Hartree-Fock or an LDA, GGA
or hybrid functional, range-separated hybrids included. Refused by name are
meta-GGAs, functionals with the VV10 term, point charges, the explicit residues, the
continued self-energy and the exact poles, a degenerate root, and STEOM states.

## Example

`examples/30_vibrations_in_gas_and_solvent.py` computes the frequencies of water with
both routes, those of an excited state, and those in a solvent:

```text
water, cc-pVDZ, cm^-1
dRPA, analytic                          1647.4    4134.7    4263.9
dRPA, central differences               1647.4    4134.7    4263.9
T1 at the same geometry, analytic       -545.3    2507.1    3957.5
Hartree-Fock, gas                       1754.4    4139.3    4248.4
Hartree-Fock, water, all follows        1714.2    4141.8    4242.3
Hartree-Fock, water, slow part held     1751.5    4151.9    4254.6
```

Every row is a set of three frequencies, a bend and two stretches. The analytic and the
numerical Hessian agree to the printed digit. T1 is not relaxed here: its first number,
shown as negative, is an imaginary frequency. In water, holding the slow charges raises
the bend by 37 cm^-1 against letting them follow.

The core of it:

```python
from pyscf import gto, scf

from src.Base.declaration import GroundState
from src.Base.numerics.constants import HARTREE_TO_CM
from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse.surface_factory import potential_energy_surface
from src.properties.hessian import surface_hessian
from src.properties.vibronic import normal_modes


def rhf(mol):
    mf = scf.RHF(mol).density_fit(auxbasis='cc-pvdz-jkfit')
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-10
    mf.kernel()
    return mf


mol = gto.M(atom='O 0 0 0.1138; H 0 0.7533 -0.4552; H 0 -0.7533 -0.4552',
            basis='cc-pvdz', verbose=0)
surface = potential_energy_surface(mol, rhf, ground_state=GroundState('rpa', 'hf'),
                                   numerics=Numerics(isdf={'level': 'G1'}))
info = {}
hessian = surface_hessian(surface, mol, route='analytic', info=info)
omega, modes, masses, _ = normal_modes(None, mol, hess=hessian)
print((omega * HARTREE_TO_CM).round(1))        # an imaginary one is negative
```

```text
[1647.4 4134.7 4263.9]
```

For an excited state give `potential_energy_surface` an `excitation`; nothing else
changes. `info` collects the asymmetry of the raw matrix and how well it obeys the sum
rule for a translation, two checks of its quality. A Hessian above the bar is kept,
warned about and flagged `hessian_asymmetric`.

`normal_modes` returns the frequencies in Hartree, the modes as columns of
mass-weighted displacements, the masses and the symmetrized Hessian. It uses the
isotope-averaged masses; pass `isotope_avg=False` for the most abundant isotopes.

## Only the softest modes

A large molecule may need only its softest modes, or an exact Hessian on them beside a
cheap one for the rest. `low_modes` (`src.properties.low_modes`) finds them from
products of the analytic Hessian with a few directions, starting from a cheap Hessian of
the same molecule. `mode_hessian` gives the force constants along a few modes that you
choose.

## Restarting a Hessian

- **Numerical route**: pass `cache_dir='forces'`. Every displaced force is stored there
  when it is finished, with the settings it belongs to. A second call reads the finished
  ones and computes the rest. A directory of another molecule, geometry or setting is
  refused.
- **Staged runs**: the `hess` stage stores its parts in the output directory. This
  covers `--hessian numerical` and `--hessian analytic-df`, pyscf's analytic Hessian of
  a density-fitted mean field, whose blocks of the response equations are kept one by
  one. Launch the same command again to continue.

## Over several processes

Inside `with distributed(comm):` ([Threads and MPI](../parallel.md)) the analytic route
divides the nuclear coordinates over the processes. For the numerical one,
`map_fn=mpi_map` together with `make=`, a function that builds the surface afresh,
gives every process whole forces of its own.

## In a solvent

A molecule vibrates faster than the solvent molecules can turn. During a vibration the
slow part of the solvent's charges therefore stays where it is, and only the fast part,
the solvent's electrons, follows. During a geometry optimization every charge follows.
So there are two Hessians with two uses:

| name | the slow charges | use |
|---|---|---|
| `'fast'` | held, each moving with the atom whose sphere it sits on | frequencies, infrared spectra, rates |
| `'equilibrium'` | follow | tells whether the geometry is a minimum |

With K the curvature of the free energy in the slow charges and C the mixed derivative
with the nuclei,

```math
H_{\mathrm{equilibrium}} = H_{\mathrm{fast}} - C^T K^{-1} C ,
```

so no curvature of the fast Hessian is smaller than the one of the equilibrium Hessian.

`solvent_hessians(make, mol, route)` returns both, as
`{'fast': (hessian, info), 'equilibrium': (hessian, info)}`. `make()` builds the solvated
surface ([Excited states in a solvent](solvated-excited-states.md)). It works for the
mean field, the direct-RPA ground state and GW-BSE states in the self-consistent loop
at equilibrium. The one-shot scheme and a state out of equilibrium have no analytic
Hessian; take `route='numerical'` there with `surface_hessian`, which gives the Hessian
of the surface as it is.

On the command line, `--hessian analytic` and `--hessian numerical` give both Hessians
in a `scheme-b` solvent. The rates use the fast one
([Photophysics](photophysics.md#the-s0-hessian)).

## Infrared intensities

The intensity of a fundamental band is proportional to the square of the change of the
dipole moment along the mode. The change with every nuclear position is the **polar
tensor**,

```math
P_{ab}(A) = \frac{\mathrm{d}\mu_b}{\mathrm{d}R_{Aa}} .
```

`infrared_intensities(polar, modes, masses)` in `src.properties.vcd` turns it into
km/mol. The polar tensor comes from `TensorResponse` below for a mean field, and from
the solvated Hessian for any state it covers: `info['diagnostics']['dipole_derivative']`.

## Vibrational circular dichroism

A chiral molecule absorbs left and right circularly polarized light differently. In the
infrared this difference is small, but it has a sign for every band, and the pattern of
signs identifies the hand of the molecule when compared with a calculation.

Two quantities describe a band of mode k with frequency w_k, S_k being the displacement
of the atoms along the mode:

```math
\begin{aligned}
\text{dipole strength:}\quad & D_k = \frac{|P \cdot S_k|^2}{2 \omega_k} \\
\text{rotational strength:}\quad & R_k = (P \cdot S_k) \cdot (\mathrm{Im}\, M \cdot S_k) .\end{aligned}
```

M is the **axial tensor**, the magnetic counterpart of the polar one. It is the overlap
of two responses of the electrons, one to a displacement of a nucleus, the other to a
magnetic field (Stephens, J. Phys. Chem. 89, 748 (1985)). R_k has opposite signs for
mirror images, and D_k is the same. Each nucleus takes its own position as the origin
of its electronic tensor (Stephens, J. Phys. Chem. 91, 1712 (1987)), so R_k does not
depend on where the molecule sits, in any basis.

```python
from pyscf import gto, scf

from src.Base.numerics.constants import HARTREE_TO_CM
from src.Base.numerics.numerics import Numerics
from src.properties.vcd import TensorResponse, vibrational_bands
from src.properties.vibronic import normal_modes

# hydrogen peroxide at its Hartree-Fock/6-31G* minimum
mol = gto.M(atom='''O  0.003982  0.698435 -0.054471; O -0.003982 -0.698435 -0.054471;
                  H  0.788314  0.891730  0.444471; H -0.788314 -0.891730  0.444471''',
            basis='6-31g*', verbose=0)
mf = scf.RHF(mol)
mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-8
mf.kernel()

omega, modes, masses, _ = normal_modes(mf)
tensors = TensorResponse(mf, Numerics())
bands = vibrational_bands(tensors.at, omega, modes, masses)
for w, d, r in zip(bands.omega, bands.dipole_strength, bands.rotational_strength):
    print(f'{w * HARTREE_TO_CM:8.1f} cm^-1   D = {d:7.2f}   R = {r:7.2f}')
```

```text
   407.9 cm^-1   D = 2259.02   R =  218.78
  1144.9 cm^-1   D =    6.73   R =   -2.58
  1496.1 cm^-1   D =  320.59   R =   14.15
  1632.5 cm^-1   D =    1.59   R =  -17.51
  4076.1 cm^-1   D =   24.68   R =    5.02
  4077.2 cm^-1   D =   87.98   R =  -15.85
```

D is in 1e-40 esu² cm² and R in 1e-44 esu² cm², the units of the experimental
literature. `examples/31_vibrational_circular_dichroism.py` relaxes the molecule and its
mirror image and shows that R changes its sign. Its numbers differ a little from those
above because it stops at the default thresholds of the optimizer:

```text
one hand
     cm^-1  IR, km/mol         D         R
     401.7      234.62   2330.03    216.58
    1146.4        1.94      6.76     -2.58
    1494.4      121.40    324.07     14.08
    1636.3        0.61      1.50    -17.04
    4076.0       24.64     24.12      4.45
    4077.3       91.66     89.68    -15.85

its mirror image
     cm^-1  IR, km/mol         D         R
     401.7      234.62   2330.03   -216.58
    1146.4        1.94      6.76      2.58
    1494.4      121.40    324.07    -14.08
    1636.3        0.61      1.50     17.04
    4076.0       24.64     24.12     -4.45
    4077.3       91.66     89.68     15.85

D in 1e-40 esu^2 cm^2, R in 1e-44 esu^2 cm^2
```

**Which electrons respond.** `TensorResponse(mf, numerics)` takes the response of the
mean field itself, closed-shell or unrestricted. Two alternatives:

- `operator=` takes the response of a Bethe-Salpeter equation
  (`bse_pair_operator` in `src.SingleReference.LinearResponse.pair_response`), together
  with `remainder=unscreened_remainder(...)`, which restores the relation between
  position and velocity that a quasiparticle Hamiltonian breaks;
- `direct_rpa_tensors(chain)` differentiates the direct-RPA energy itself. `chain` is
  the ground-state surface of `GroundState('rpa', ...)` on a density-fitted or
  interpolated mean field in the gas phase.

**Enhancement by low-lying states.** An excited state a few thousand wavenumbers above
the ground state, as in some transition-metal complexes, lends its intensity to the
vibrations (Nafie, J. Phys. Chem. A 108, 7222 (2004)). `vibrational_bands(...,
enhanced=True)` evaluates the tensors at the frequency of each mode, which includes this
for all states at once. The effect depends sensitively on the energy of that state. A
measured energy can be put in place of the computed one with
`TensorResponse(..., states=FittedStates(omega, X, Y, fitted))`, where omega, X, Y are
roots of the same operator; couplings and moments stay as computed. A vibration that lies
at the energy of such a state is flagged `fitted_state_resonance`.
`VibrationalTensors.with_enhancement` adds the enhancement of one response to the static
tensors of another, for example of a BSE to those of the direct RPA.

**Checks and limits.** `VibrationalTensors.velocity_charge` compares the length and
velocity forms of the polar tensor: in a complete basis it is the charge of the molecule.
Bands belong to a minimum, so relax first with the same method; an imaginary mode is
refused. Unrestricted mean fields are refused where pyscf forms their Fock derivative only
in part: in a continuum, with a core Hamiltonian of their own, for meta-GGA and VV10
functionals, with interpolated exchange, and with fractional occupations.
