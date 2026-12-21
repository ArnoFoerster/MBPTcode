# Coupled cluster

The coupled-cluster code (`src/SingleReference/CC/`) has one folder per method:

| folder | what it holds |
| --- | --- |
| `drivers/` | the entry points: `ee.excitation_energies` (singlet and triplet excitation energies on density-fitted integrals) and `ip_ea.ionization_energies` / `ip_ea.electron_affinities` |
| `dfbase/` | what the density-fitted models share: the space of one spin, the Hamiltonian built from the factors B[Q,p,q], arrays on a GPU, vector packing, checkpoints |
| `fno.py` | frozen natural virtuals for every truncated run: the virtual density of the ground state and of each target state (MP2, excited-state and electron-attachment densities), and the natural orbitals kept from it, with forced orbitals and irrep blocks; EE-CC3 uses it, and the CCSDT IP/EA runs take their increments from it |
| `cc2/` | RI-CC2 with the doubles folded onto the singles, and the CC2 amplitudes that CC2 forces and properties need |
| `ccsd/` | the density-fitted CCSD ground state and EOM-CCSD, on the RI-CCSD kernel |
| `cc3/` | CC3 ground state and roots, its triples, and the triples corrections T(CC2), T(CCSD) and CCSDR(3) |
| `mlcc/` | multilevel CC3: CC3 triples in a small space, CCSD doubles in a larger one, CC2 outside |
| `ccsdt/` | CCSDT on four-index integrals: the ground state (`ground/`), Lambda (`lambdas/`), EOM-CCSDT (`eom/`), the one-particle density (`density/`) and the pdaggerq terms (`generated/`) |
| `ucc/` | the IP-UCC ladder (IP-UCC2, IP-UCC3) |

Imports go one way: `drivers` -> `mlcc` -> `cc3` -> `ccsd` -> `cc2` -> `dfbase`. `ccsdt` and `ucc` import nothing
from that chain, and the chain (all but `drivers`) imports nothing from them. `tests/test_layering.py` checks this.

## Density-fitted CC2, EOM-CCSD, CCSDR(3), CC3 and multilevel CC3

`drivers/ee.py` computes closed-shell singlet and triplet excitation energies of large molecules from density-fitted
integrals. CC2 always runs first. On top of it the caller names any of: the triples correction of the CC2 state
(`t_cc2`, `t_ccsd`), EOM-CCSD (`eom_ccsd`), CCSDR(3) (`ccsdr3`), CC3 (`cc3`) and multilevel CC3 (`mlcc3`). The
settings, frozen natural virtuals among them, are in the `cc3` section of `Numerics`. `tools/ee_cc3/run_cc2_triples.py`
runs it from an xyz file, on the CPU or a GPU.

On a GPU (`Numerics(cc3={'device': 'gpu'})`, or `--device gpu` of the runner; CuPy and a CUDA device are
required, and a missing one is refused) the triples passes, the CCSD ground state and EOM-CCSD run on the device,
and so do the CC2 products while their arrays fit (`cc2_on_device`); the SCF stays on the host. A run plans its device and page-locked host memory once, in
`Base/utils/device_budget.py`, from the request of each part of the calculation, and never from a reading of the
free memory at the time. What does not fit the device goes to host memory: the doubles stay on the host when they
would not fit (`device_doubles`, `--device-doubles`: `auto`, `device` or `host`), and the triples batches that do not
fit the device cache are kept in page-locked host memory up to `t3_host_cache_gb`. A spin's roots hand the device to
the other spin's, and each space drops its RI-CCSD kernel when its roots are done. Every placement gives the same
numbers to rounding. The contractions of these codes go through one entry point (`Base/utils/contract.py`), and
`Base/utils/device_profile.py` reads the time of each when a profile is on.

## CCSDT and EOM-CCSDT

CCSDT amplitudes and Lambda equations, restricted and spin-orbital, the CCSDT one-particle density and EOM-CCSDT
(IP/EA/EE), generated with pdaggerq. For CCSD and EOM-CCSD on four-index integrals use pyscf's (`pyscf.cc.CCSD`,
`pyscf.cc.eom_rccsd` / `eom_gccsd`); the CCSD density wrappers in `CC/ccsdt/density/pipeline.py` call pyscf, and
`EOMCC` refuses `level='ccsd'` and points to pyscf or to `drivers/ee.py`.

The CCSDT density and EOM-CCSDT take an RHF reference; a UHF one is refused.
An amplitude or Lambda solve that runs out of iterations warns
(`CCNotConverged`) and reports `converged=False` instead of raising, and an
EOM solve with unconverged roots warns (`UnconvergedEOMRoots`) and says which
in `EOMResult.converged` ([Warnings, flags and refusals](../warnings.md)).

`EOMCC.kernel(sector, nroots)` with `nroots` at or above `manifold_dim(sector)`
diagonalizes the whole projected Hbar densely, so every degenerate cluster is
complete; below that it runs the Davidson. `EOMResult.transition_densities()`
pairs the left eigenvectors with the right ones per eigenvalue cluster, so
degenerate states (spin multiplets, p shells) work. A state whose left
eigenvector is not found warns (`UnpairedEOMStates`), is listed in
`EOMResult.unpaired_states` and is left out of the sums built from the
densities: the polarizability and the G0W@CC self-energy. The G0W@CC
self-energy is the Lehmann sum over the `nroots` states it is given; the
paper's numbers need all of them.

The right roots of the IP and EA sectors are solved on spin blocks
(`CC/ccsdt/eom/ip_ea_restricted.py`): the same matrix restricted to the cation with
an alpha hole or the anion with an alpha electron added, which holds every spin
state once. `kernel('ip', nroots=4)` returns the four lowest distinct states
(a doublet once, not twice as in the spin-orbital problem), and
`EOMResult.amplitudes(n)` gives the spin blocks (`r1_a`, `r2_aaa`, ...).

```python
from pyscf import gto, scf
from src.SingleReference.CC.ccsdt.eom.eom import EOMCC

mol = gto.M(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692', basis='sto-3g')
eom = EOMCC(scf.RHF(mol).run(), level='ccsdt')
print(eom.kernel('ip', nroots=3).omega)      # three lowest IPs, Hartree
```

## Ionization energies and electron affinities

`drivers/ip_ea.py` gives ionization energies (`ionization_energies`) and electron affinities (`electron_affinities`)
of a closed-shell molecule, one per orbital: the root with the largest weight on that orbital's 1h (IP) or 1p (EA)
determinant. With no orbitals named it takes the `nstates` highest occupied orbitals (IP) or lowest virtual ones (EA),
so every method answers for the same orbitals. The methods are `eom_ccsdt` (IP and EA) and `ip_ucc2`, `ip_ucc3` (IP
only). EOM-CCSDT runs on the CPU, or on a GPU with `Numerics.ccsdt.device='gpu'`. There, a large EA sector can hold
its 3p2h block sliced over several GPUs (`Numerics.ccsdt.ea_sliced=True`). The driver never makes that choice from the
free memory: if the whole EA sector does not fit the GPU, it stops and says so. All electrons are correlated.

```python
from pyscf import gto, scf
from src.SingleReference.CC.drivers.ip_ea import electron_affinities, ionization_energies

mf = scf.RHF(gto.M(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692', basis='sto-3g')).run()
for row in ionization_energies(mf, 2, 'eom_ccsdt')['roots']:
    print(row['orbital'], row['energy_ev'])        # the two highest occupied orbitals, eV
print(electron_affinities(mf, 1, 'eom_ccsdt')['roots'][0]['energy_ev'])
```

## High-order coupled cluster in an active space

An active space too large for FCI or DMRG (tens of electrons in tens of
orbitals) can be solved by CCSDT or CCSDTQ instead. `CoupledClusterSolver`
runs pyscf's implementation of these methods by Jin, Hillenbrand, Berkelbach
and Zhai (J. Chem. Phys. 165, 144109 (2026)). It works like the other
active-space solvers in `EffectiveHamiltonian/solvers/backends.py`. It takes a
one-body matrix `h1` and a two-body tensor `(pq|rs)` over the active orbitals, and
returns the energy without the core constant.

It first solves Hartree-Fock inside the active space, starting from the
lowest orbitals of the basis the Hamiltonian is written in. Then it runs
coupled cluster on that reference. `order=3` gives CCSDT and `order=4` gives
CCSDTQ. A closed-shell sector uses the spin-adapted (spin-free) code. An
open-shell sector (for example the triplet, `spin=2`) uses spin-unrestricted
CCSDT on a UHF reference. There is no open-shell CCSDTQ.

It gives energies only, and one state per call: the lowest state of the
spin sector asked for (`spin=0` the lowest singlet, `spin=2` the lowest
triplet), so `nroots` is 1. Excited states of the same spin (S1 above S0) are
out of reach, and there are no density matrices: `rdms` raises an error.
Through the driver, paired electrons give the lowest singlet even where a
triplet lies lower; `'pyscf_fci'` there returns the triplet. A downfolded Hamiltonian usually lacks the p <-> q symmetry
of bare integrals. The solver takes it as it is: any real Hermitian two-body
operator works, and nothing is averaged.

The active-space dispatcher picks it by name:
`solvers.solve.solve('ccsdt', g_eff, ...)` or `'ccsdtq'`, or
`h.solve('ccsdt')` on a downfolded Hamiltonian. Like `'pyscf_fci'` and `'dmrg'`, it refuses a three-body
vertex and a non-Hermitian `g_eff` rather than dropping either. The cost grows
as N^8 for CCSDT and N^10 for CCSDTQ, and memory is mostly the highest
amplitudes. If the reference or the amplitudes do not converge, the solver
warns and records it in `solver.last_result`
([Warnings, flags and refusals](../warnings.md)).

```python
from pyscf import ao2mo, gto, mcscf, scf
from src.EffectiveHamiltonian.solvers.backends import CoupledClusterSolver

mol = gto.M(atom='O 0 0 0.117; H 0 0.755 -0.471; H 0 -0.755 -0.471',
            basis='6-31g', verbose=0)
mc = mcscf.CASCI(scf.RHF(mol).run(), 6, 4)
h1, ecore = mc.get_h1eff()
eri = ao2mo.restore(1, mc.get_h2eff(), 6)

solver = CoupledClusterSolver(order=4)                 # CCSDTQ
energy = solver.roots(h1, eri, 6, (2, 2))[0][0] + ecore
print(energy, mc.kernel()[0])        # four electrons: CCSDTQ is exact here
print(solver.last_result['converged'])
```
