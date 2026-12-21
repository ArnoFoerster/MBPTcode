# Installation

Requires Python 3.10+, NumPy, SciPy, PySCF, opt_einsum and threadpoolctl:

```bash
pip install numpy scipy pyscf opt_einsum threadpoolctl
```

`threadpoolctl` pins BLAS to one thread inside the thread pools of the
quasiparticle root scan and similar per-state loops
(`Base/utils/parallel/threads.py`). Without it the code runs and gives the
same results, but those loops may oversubscribe the cores. Thread settings are
under [Threads](parallel.md#threads).

`opt_einsum` is imported at module load by `Base/utils/cached_einsum.py`, which most of
the tree pulls in, so it is not optional.

The restricted coupled-cluster integral path and the determinant-basis
active-space solver
(`EffectiveHamiltonian.solvers.backends.ExactDiagonalizationSolver`, the
default backend of `EffectiveHamiltonian.solvers.solve.solve`) need
`openfermion`, which is imported only when they are reached:

```bash
pip install openfermion
```

Four more optional dependencies, each imported only when the feature is
reached:

```bash
pip install geometric        # geomeTRIC relaxation, in properties.optimize
pip install cppe             # polarizable embedding from a real potential file
pip install pyscf-dispersion # D3/D4 empirical dispersion
pip install torch            # src/autograd_oracle: a torch reference for the GW-BSE forces, tests only
```

`EffectiveHamiltonian.solvers.backends.Block2DMRGSolver` additionally needs
`block2`:

```bash
pip install block2
```

block2's wheel links its own OpenMP runtime. With an MKL build of NumPy
(Intel's runtime), importing block2 after NumPy aborts the process (`OMP:
Error #15`) instead of raising a catchable error, while importing block2
first works; so `block2` must be imported before `numpy` in any process that
uses both. `KMP_DUPLICATE_LIB_OK=TRUE` suppresses the abort but can deadlock
the DMRG sweep.

The coupled-cluster active-space solver
(`EffectiveHamiltonian.solvers.backends.CoupledClusterSolver`) uses pyscf's
CCSDT and CCSDTQ, which ship with recent pyscf (2.12.1 has them). Its tensor
contractions run on `pytblis` when that is installed (`pip install pytblis`),
else on pyscf's own einsum; the results are the same.

`psutil` is optional: off Linux, where pyscf cannot read a process's resident
size, the memory budgets of the ISDF and DF builds and of the EE-ADC Davidson
(`Base.utils.parallel.memory.current_memory_mb`) subtract what the process
already holds only when it is installed.

```bash
pip install psutil
```

`PolarizableSites`' own hand-rolled coupled-dipole response and PCM solvation
need nothing beyond pyscf.

The distributed eigensolve needs `mpi4py` and ELPA's `pyelpa`, both
optional; see [Distributed eigensolve](parallel.md#distributed-eigensolve).

The code generators in `src/CodeGeneration` (they derive the ADC, MPn
density, coupled-cluster and QDPT equations and write them out as NumPy
modules) need `pdaggerq`. The hand-written methods do not; the generated
charged-ADC levels (`ADCSolver(mf, level=..., pdaggerq=True)`: ADC(2) to
ADC(5) for ionization potentials and electron affinities) need the modules the
generators write, and those are not part of the repository: you produce them
on your own machine.
pdaggerq is not on PyPI; it builds from source with CMake:

```bash
git clone https://github.com/edeprince3/pdaggerq.git && cd pdaggerq && git checkout f3a1f29 && python -m pip install .
```

Then, from the repository root, `python src/CodeGeneration/generate_adcn.py`
writes the ADC(2), ADC(3) and ADC(4) base blocks to
`src/SingleReference/ADC/generatedADC/` (about a minute); `python
src/CodeGeneration/generate_adc.py` reports what each ADC order still lacks, and
`generate_adc.GenerateADC()` generates every registered module through ADC(5)
(the ADC(5) U^(4) derivation alone runs well over half an hour).
`generate_adc.GenerateRuntime(orders=(2, 3, 4))` writes everything the
generated charged-ADC solvers import at those orders (the dense blocks, the
matrix-free apply modules, their density-fitted twins, the Laplace and
Goldstone-diagram modules); add 5 for ADC(5), whose Laplace modules run to
hundreds of MB. A level whose modules are missing raises an ImportError
naming the call that writes them, and its tests are skipped.

```python
from pyscf import gto, scf
from src.CodeGeneration.generate_adc import GenerateRuntime
from src.SingleReference.ADC import ADCSolver

GenerateRuntime(orders=(2, 3, 4))          # once per machine, about 15 minutes
mol = gto.M(atom='O 0 0 0.117; H 0 0.757 -0.467; H 0 -0.757 -0.467', basis='sto-3g')
mf = scf.RHF(mol).run()
e, Z = ADCSolver(mf, level='adc4', pdaggerq=True, ntau=12,
                 construction='diagrammatic').solve()   # ADC(4)+ names its construction
print(e, Z)                                # the HOMO ionization pole (Hartree) and its weight
```
The unitary coupled-cluster equations (`src/SingleReference/CC/ucc`) come from
a generator of their own, `src/CodeGeneration/ucc`, which is plain Python and
needs neither pdaggerq nor anything else beyond NumPy. Their modules are not
part of the repository either; each variant is written once per machine into
`src/SingleReference/CC/ucc/generated/` (seconds for two commutators, under two
minutes for three with 3h2p), and a missing or outdated one raises an
ImportError naming the call:

```python
from pyscf import gto, scf
from src.SingleReference.CC.ucc.cache import UCCSpec
from src.CodeGeneration.ucc.generate import GenerateUCC
from src.Base.numerics.constants import HARTREE_TO_EV
from src.SingleReference.CC.ucc.ucc import IPUCC

GenerateUCC(UCCSpec(rank=2, bch=2, kmax=3))   # UCCSD, two commutators, 1h + 2h1p + 3h2p
mf = scf.RHF(gto.M(atom='Ne', basis='6-31g')).run()
ucc = IPUCC(mf, rank=2, bch=2, kmax=3, frozen_core=1)
ucc.solve_ground()
ip, vector, z = ucc.principal_ip(ucc.homo())
print(ip * HARTREE_TO_EV, z)                   # the 2p ionization potential (eV) and its 1h weight
```

`spin='restricted'` (with `UCCSpec(..., spin='restricted')`) solves the same
equations in the spin blocks of the closed-shell reference, with the same
energies and a smaller cation space; its holes are spatial orbital indices.
`src/SingleReference/CC/ucc/presets.py` names the members of the ladder
(`ip_ucc_preset(mf, 'qucc')` is UCCSD with two commutators, `'ucc2'` is IP-UCC2,
`src/SingleReference/CC/ucc/ucc2.py`, which needs no generated code, and
`'ucc3'` is IP-UCC3, `src/SingleReference/CC/ucc/ucc3.py`, exact through fourth
order, from `GenerateUCC(UCCSpec(rank=3, bch=4, kmax=3, spin='restricted',
truncation='ucc3'))`, 40 s on a workstation with two threads).
The Dyson form (`src/SingleReference/CC/ucc/dyson.py`, `DysonUCC`) adds the
electron-attachment satellites and gives IPs and electron affinities from one
matrix (`ea(a)` returns E_0 - E_{N+1}: positive for a bound anion, negative
for an unbound attachment state above E_0); it reads the restricted module and
a Dyson module of the same variant,
`GenerateUCC(UCCSpec(rank=2, bch=2, kmax=2, spin='restricted'),
UCCSpec(rank=2, bch=2, kmax=2, spin='restricted', dyson=True))`.
`src/SingleReference/CC/ucc/folded.py` folds either matrix onto the orbitals,
the self-energy in pole form.
Four or more nested commutators (`bch >= 4`) are built with 1h + 2h1p only
(`kmax=2`); `kmax=3` is refused there, because the 3h2p blocks would need
intermediates shared across their amplitude chains, which the generator does
not build yet. At four commutators the restricted module is about 40 MB of
generated Python (about 2.5 minutes to generate); importing it compiles the
code and peaks at about 4.5 GB of memory, more than any array of a small
molecule needs. `GenerateUCC(spec, workers=n)` writes the same module with its
blocks generated in n processes (call it under `if __name__ == '__main__':`
on macOS, where the workers are spawned).

The generator tests skip when pdaggerq is missing. The diagram engine
(`src/CodeGeneration/diagrammatic`) and the QDPT generator also need `networkx`
(`pip install networkx`; openfermion already pulls it in). The MPn-density, CC
and QDPT generators rewrite modules that are part of the repository; a
regeneration differs from them in the header comments at least, so compare
before keeping one.

There is no build step. Run from the repository root so that `src` is
importable.
