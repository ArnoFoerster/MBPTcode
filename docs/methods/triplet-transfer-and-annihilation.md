# Triplet transfer and triplet-triplet annihilation

Two processes move excitation energy between neighbouring molecules in their triplet
states:

- **triplet energy transfer** (Dexter transfer): a donor in its triplet state T1 gives
  its excitation to an acceptor, T1 + S0 -> S0 + T1;
- **triplet-triplet annihilation** (triplet fusion): two molecules in T1 meet, and one
  leaves in its excited singlet state, T1 + T1 -> S1 + S0. This is how upconversion turns
  two photons of low energy into one of higher energy.

This page computes the electronic coupling of the second process and the rates of both.

## The rate

Both rates are golden-rule rates,

```math
k = w\, \frac{2\pi}{\hbar}\, |V|^2\, \rho(E) .
```

V is the electronic coupling between the initial and the final state. $\rho(E)$ is the
density of vibrational states at the released energy E, weighted with the overlaps of the
vibrational wavefunctions of both molecules. w is a spin factor. Two triplets meet in
nine spin states: one with total spin 0, three with total spin 1, and five with total
spin 2. Only the first can become S1 + S0, so w = 1/9 (`TTA_SPIN_WEIGHTS['singlet']`).
For triplet transfer w = 1.

## The coupling of annihilation

The initial state is the pair of triplets coupled to total spin zero, called 1(TT). It
reaches the singlet in two ways: directly, and through charge-transfer states, in which
an electron has moved from one molecule to the other:

```math
V_{\mathrm{eff}}(E) = V_{\mathrm{direct}} + v_{TT}^T \left( E - A_{cc} \right)^{-1} v_S .
```

$v_{TT}$ couples 1(TT) to the charge-transfer states, $v_S$ couples these to the singlet, and
$A_{cc}$ is the block of the excited-state matrix between them. E is by default the mean of
the energies of the two states that V_eff connects. This is the model of the
singlet-fission literature (Smith and Michl, Chem. Rev. 110, 6891 (2010); Berkelbach,
Hybertsen and Reichman, J. Chem. Phys. 138, 114102 (2013)).

The states belong to the molecules one by one. They are made in three steps: orbitals of
the pair are localized on each molecule, the BSE or ADC(2) matrix is written in them,
and the wanted states of each molecule are taken out as the explicit space, with
everything else folded in (`FragmentPartition` in `src.fragments.partition`).

## Example

`examples/33_triplet_annihilation.py` does this for two stacked ethylene molecules with
BSE@GW:

```text
site 0.0: E(S1) = 9.028 eV, E(T1) + E(T1) = 9.301 eV
    coupling: direct -0.57, through charge transfer 17.51, total 16.94 cm^-1
site 0.1: E(S1) = 9.126 eV, E(T1) + E(T1) = 9.301 eV
    coupling: direct 0.17, through charge transfer 3.16, total 3.33 cm^-1
site 0.2: E(S1) = 9.264 eV, E(T1) + E(T1) = 9.301 eV
    coupling: direct -0.00, through charge transfer -0.00, total -0.00 cm^-1
rate from an encounter pair at 300 K: 6.22e+09 s^-1 (0.20 eV released)
```

Each molecule has three singlet states close in energy here, and each has its own coupling.
Most of it goes through the charge-transfer states. The last line uses the largest
coupling and made-up vibrational data.

The golden rule holds for weak coupling. At a distance where the molecules touch, the
coupling can reach a thousand cm^-1, and the rate formula no longer applies.

The calls in short, `singlet` and `triplet` being the BSE operators of the two spins on
the same mean field `mf`:

```text
orbitals = FragmentOrbitals.from_mf(mf, [atoms of A, atoms of B])
s = FragmentPartition.build(singlet, orbitals, sites={0: 1, 1: 1},
                            ct={(0, 1): 1, (1, 0): 1})
t = FragmentPartition.build(triplet, orbitals, sites={0: 1, 1: 1})
couplings = tta_coupling(s, t, mf, 'cc-pvdz-jkfit')
```

`sites` says how many local excitations each molecule gets and `ct` how many
charge-transfer states each direction gets. Both partitions have to use the same
`orbitals` object. `tta_coupling` (`src.fragments.tta_coupling`) returns one entry per
singlet, `'site 0.0'` for the first excitation of the first molecule, with

| field | meaning |
|---|---|
| `e_s1`, `e_tt` | energies of the singlet and of the triplet pair |
| `v_direct`, `mediated`, `v_eff` | the direct part, the part through charge-transfer states, and their sum |

All are in Hartree. The energy released comes from the relaxed molecules and not from
these vertical energies.

## From the coupling to a rate

Each molecule changes its state. A `Transition` (`src.photophysics.transfer_rates`) holds
its change of energy, from minimum to minimum, and how strongly each vibration is
displaced (the Huang-Rhys factors). `transition_from_gradients` makes the latter from the
forces of the two states at the ground-state minimum and the ground state's normal modes
([Vibrations](vibrations.md)).

```python
from src.Base.numerics.constants import HARTREE_TO_CM, HARTREE_TO_EV
from src.photophysics.transfer_rates import (TTA_SPIN_WEIGHTS, Transition,
                                             dexter_rate, transfer_rate)

stretch = [1400 / HARTREE_TO_CM]                  # one vibration on each molecule
down = Transition('A', 'T1', 'S0', -1.4 / HARTREE_TO_EV, [1.0], stretch)
up = Transition('B', 'T1', 'S1', 1.2 / HARTREE_TO_EV, [0.8], stretch)
annihilation = transfer_rate(10 / HARTREE_TO_CM, (down, up), 300.0,
                             lambda_env=0.1 / HARTREE_TO_EV,
                             spin_weight=TTA_SPIN_WEIGHTS['singlet'])
print('annihilation %.2e 1/s, backwards %.2e 1/s'
      % (annihilation['k'], annihilation['k_reverse']))

accept = Transition('B', 'S0', 'T1', 1.3 / HARTREE_TO_EV, [1.0], stretch)
transfer = dexter_rate(10 / HARTREE_TO_CM, down, accept, 300.0,
                       lambda_env=0.1 / HARTREE_TO_EV)
print('triplet transfer %.2e 1/s' % transfer['k'])
```

```text
annihilation 2.17e+09 1/s, backwards 9.46e+05 1/s
triplet transfer 1.22e+10 1/s
```

The numbers that go in here are made up. `lambda_env` is the reorganization energy of
the surroundings. The result also holds the classical (Marcus) rate `k_marcus`, the
total reorganization energy and the driving force.

The coupling of triplet transfer comes from `dexter_coupling` in
`src.fragments.transfer`.

## Limits

- Two molecules, closed-shell, in the Tamm-Dancoff form (`bse_tda=True`) or ADC(2). A
  partition of the full BSE is refused.
- The singlet partition needs charge-transfer states; without them the call is refused.
- The annihilation channels that end in a higher triplet or a quintet have no coupling
  here, and double charge-transfer states are left out.
- The rate starts from two molecules that have already met. Diffusion is not included.
