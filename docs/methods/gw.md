# GW and linear response

**Screening** — static RPA screened Coulomb interaction W, and the screened
C^(1) block of the screened multichannel Dyson equation, following
Romaniello and Berger, [arXiv:2603.27329](https://arxiv.org/abs/2603.27329).

**GW / linear response** — G0W0 and eigenvalue-self-consistent GW on the
real and imaginary axes, Casida/RPA/BSE, RPA correlation energies.

Three routes reach the same quasiparticle energy and differ only in cost:

| function | how W and Sigma are built | cost |
|---|---|---|
| `calc_qp_energy` | Casida problem solved explicitly | O(N⁶) |
| `solve_qp_energy_imaginary_axis` | quadrature on an imaginary-frequency grid | O(N⁴) |
| `solve_qp_energy_space_time` | pointwise product in imaginary time, on a separable (ISDF) factorization of the ERIs | O(N³) |

All three take an unrestricted (UHF/UKS) reference, with `spin_channel=`
naming the channel: one W from both spins' polarizabilities, the self-energy,
static exchange and continuum shift of the channel asked for. The space-time
route's blocked (`freq_block`, `scratch_dir`) and sliced paths stay
restricted; ROHF/ROKS and fractional occupations are refused.

The space-time route builds the self-energy once per evaluation: each
imaginary-time point's Sigma is formed once, on one process, and every
quasiparticle's matrix element is read from that one build, so asking for
all orbitals costs what asking for one does. On one process the build is in
the AO basis and transformed; over several processes each time point is
built on one of them from the grid tiles, in the orbital basis
(C^T Sigma_AO C), the same bits at any process count.

A correlated density matrix is passed to any of them as
`dm_correction=`.

Each route reaches the real axis by a continuation,
`calc_qp_energy(..., continuation=...)`: `'pade'` (Thiele-Pade of
Sigma_c(i.omega), the default on the imaginary-axis routes, no analytic
gradient); `'cd'` (contour deformation — the omega' contour rotated onto the
imaginary axis, the poles of G it sweeps over collected as residues, no
continuation at all); `'laplace'` (the same residues by a Laplace quadrature,
space-time route); `'sop'` (W modelled by M poles fit on the imaginary axis,
so Sigma_c is closed-form and never evaluated off it, valence states only,
space-time route); and `'spectral'` (the Lehmann sum at omega + i.eta, the
Casida route's only one). `MODE_CONTINUATIONS` is the validity table pairing
modes with the continuations they accept; a keyword another continuation
reads raises `TypeError` naming both.

**The quasiparticle equation** is solved by one root finder on every route
(`src/Solvers/qp_equation.py`): it scans windows that widen outward from the
mean-field level, brackets each root, refines it by safeguarded Newton, and
keeps the root of largest pole strength Z. A level without a quasiparticle
(no Z above 1/2 in any window) keeps the largest Z of all the windows. Along a
geometry walk it follows the root the last accepted geometry kept instead. A
root whose Z lies outside (0, 1] is kept, warned about and flagged
(`'z_outside'`), and a state without any root is a NaN flagged `'no_root'`;
neither is refused ([Warnings, flags and refusals](../warnings.md)).

A dense route (`GW.quasi_boson`, `BSE.quasi_boson_bse`) builds the
same dRPA/BSE amplitudes as an explicit auxiliary-boson diagonalization rather
than a Davidson iteration — bitwise the physics of `casida(eta=0)`, at O(N^6),
and what the dense analytic gradients ([Gradients](gradients.md))
differentiate.

**evGW** — `calc_qp_energy(..., self_consistency='evGW')` drives any of those
three routes to a fixed point: the quasiparticle energies are reinjected into
G and P₀ until the spectrum stops moving, with every eigenvalue updated, DIIS
acceleration and convergence decided on the HOMO and LUMO. The equation stays
anchored on the mean field while the screening follows the iterate — anchored
on the iterate instead, each cycle adds its own correction a second time and
the gap runs away without ever converging. `evgw_eigenvalues` returns the whole
converged spectrum and a record of how it got there; a loop that runs out of
cycles returns its last iterate with `info['converged']` False and warns
(`EvGWNotConverged`). A level whose equation has no root in a cycle keeps its
energy, so that the others can go on, and is named in `info['held']` and a
warning (`EvGWLevelHeld`). See `examples/12_evgw.py`.
`self_consistency='evGW0'` reinjects them into G alone: the mean field's P₀ and
W stay and only the poles of Σ_c move, on the Casida route.

**qsGW** — `self_consistency='qsGW'` (or `'qsGW0'`, W kept at the mean field)
runs the quasiparticle-self-consistent loop on the Casida route: a static
Hermitian self-energy replaces v_xc, h + J + K + Σ̃ is diagonalized, and the
orbitals and eigenvalues are reinjected until the density and the frontier
eigenvalues stop moving. Σ̃ is the SRG-regularized form of Marie and Loos
([J. Chem. Theory Comput. 19, 3943 (2023)](https://doi.org/10.1021/acs.jctc.3c00281))
at flow s = 100 Ha⁻² (`Numerics(qsgw={'flow': ...})`). Kotani's mode A
(`flow=None`) carries each high virtual's crossing of a pole of Σ into the
occupied–virtual block at size 1/η, so its loop converges at some broadenings
and not at others. `qsgw_eigenvalues`
returns the spectrum, the orbitals and, for a BSE on top, the DF factors and
static W of the result. Restricted or unrestricted
(per-spin Fock and Σ̃ around one W), in the gas phase or a continuum: there
the SCF's PCM potential stays in the Fock matrix every cycle and the solute's
response to its own added charge enters as a static operator from the
screened reaction field ΔW, whose diagonal is Duchemin et al.'s Eq. (18).

**The window problem (f_ov and the static update)** — two `Numerics(qp=...)`
choices, both `'none'` by default (the route as above), turn the diagonal
equation into the Dyson equation of F[D] + Σc(ω) on a window of F[D]'s
eigenvectors (`matrix_levels` levels on either side of the gap, occupied ones
within `matrix_valence` Ha of mid-gap), F the mean field's h + J − K/2.
`f_ov='rotated'` builds G0, W0, the BSE kernel and the vertex on the orbitals
that diagonalize F of the mean field's density in the occupied and the
virtual block (the renormalized-singles reference of Li and Yang,
[J. Phys. Chem. Lett. 13, 9372 (2022)](https://doi.org/10.1021/acs.jpclett.2c02383)):
what a Kohn-Sham start leaves is the occupied–virtual block f_ov, which
replaces Σx − v_xc, and the density gains the singles term
f_ia/(e_i − e_a). `static_update='dlin'` adds the linearized density of the
self-energy to D, the one-shot static self-energy; `static_update='dyson'`
takes D1 = −G1(β⁻) instead, G1 = [(iω + μ) − F_ref − Σc(iω)]⁻¹ solved once on
the fermionic IR grid (its electron count, which a one-shot G does not
conserve, is recorded in `out['fov_mode']`). On `mode='casida'` the
poles are summed at η = 0 (GW, GWGammaInf, PSD; `'dlin'` for GW and
GWGammaInf); on `'imagfrequency'` and `'space-time'` (GW@RPA) the full
Σc(μ + iω) matrix is continued element by element by the route's Padé, and
the three routes agree within their quadrature:

```python
from pyscf import dft, gto
from src.Base.numerics.numerics import Numerics
from src.SingleReference.GW.qp_energy import calc_qp_energy

mol = gto.M(atom='O 0 0 0; H 0 .757 .587; H 0 -.757 .587', basis='cc-pvdz')
mf = dft.RKS(mol, xc='pbe').density_fit(auxbasis='cc-pvdz-ri').run()
numerics = Numerics(qp={'f_ov': 'rotated', 'static_update': 'dlin'})
print(calc_qp_energy(mf, selfenergy='GWGammaInf', polarizability='BSE',
                     numerics=numerics))      # HOMO, eV
```

**The grid subspace (space-time BSE)** — on `mode='space-time'`, GWGammaInf
with RPA or BSE screening and the BSE-screened GW, `'GW@BSE'`, solve the Casida
problem in the span of space-time vectors u_P(ia) = φ_i(r) e^{ε_i τ}
φ_a(r) e^{−ε_a τ} on points of the ISDF grid instead of building χ0(iτ): the
Riccati equation of the response with tensor-hypercontracted amplitudes
projected on that span (Pimpel, Morales, Grüneis and Pierce,
[arXiv:2611.26871](https://arxiv.org/abs/2611.26871)) is the Casida problem
of the projected blocks. The build costs N⁴ and the solve M³ in the number M
of vectors kept. The self-energy is the Casida route's on that spectrum, its
poles summed exactly (no broadening, no continuation); its amplitudes are
formed in row form on the coefficients of X and Y in the vectors, never
expanded to the particle-hole space. The grid is
`numerics.isdf`'s; `numerics.isdf.subspace` sets the vectors per orbital
(`ratio`, 20 by default: the HOMO and LUMO of octane within 0.05 meV of the
full problem), the imaginary times (`taus`), the two cuts that drop
dependent vectors and the precision of the dressed three-index tensor
(`'double'` or `'single'`) and the exponential-sum nodes of the
linearized density (`laplace_nodes`); `ratio=None` takes every grid point,
which on a small molecule spans the particle-hole space and gives the Casida
route's energies. GW with RPA screening stays on the χ0(iτ) route, and plain `'GW'`
with `polarizability='BSE'` is refused there (its GW keeps RPA screening on
every route);
`out['space_time_route']` names the route taken:

```python
from pyscf import gto, scf
from src.Base.numerics.numerics import Numerics
from src.SingleReference.GW.qp_energy import calc_qp_energy

mol = gto.M(atom='O 0 0 0; H 0 .757 .587; H 0 -.757 .587', basis='cc-pvdz')
mf = scf.RHF(mol).density_fit(auxbasis='cc-pvdz-ri').run()
numerics = Numerics(isdf={'level': 'G2'})
out = {}
print(calc_qp_energy(mf, selfenergy='GWGammaInf', polarizability='BSE',
                     mode='space-time', numerics=numerics, out=out))  # HOMO, eV
print(out['space_time_subspace'])   # vectors kept, roots, screening, Z
```

The window problem of `numerics.qp` (`f_ov` and `static_update='dlin'`, the
one-shot static self-energy) runs on this route too: the amplitudes on the
window vectors in row form, and the linearized density with every pole
denominator written as an exponential sum on the run's pole range (N⁴, no
amplitude array): the tabulated minimax time grid of at least
`laplace_nodes` nodes that represents 1/x and 1/x² to 1e-6, the same nodes
on every machine, positive weights. `static_update='dyson'` is not built
there. Two route
keywords make a long run restartable: `subspace_points` (a file the vectors
are written to, and read from by a later run, rotated into its orbital
gauge) and `dlin_checkpoint` (a path prefix: the linearized density saves
its partial sums and resumes from them, with the same nodes):

```python
numerics = Numerics(isdf={'level': 'G2'},
                    qp={'f_ov': 'rotated', 'static_update': 'dlin'})
out = {}
print(calc_qp_energy(mf, selfenergy='GWGammaInf', polarizability='BSE',
                     mode='space-time', numerics=numerics, out=out,
                     subspace_points='water_points.npz',
                     dlin_checkpoint='water_dlin'))       # HOMO, eV
print(out['space_time_subspace']['dlin'])   # nodes, error, cancellation
```

**Vertex-corrected self-consistent GW** — `solve_qp_energy_scgw` iterates GW
to self-consistency on the imaginary axis; with `vertex=ScGWVertex(...)` the
self-energy it converges is GWGammaInf's, built from the dressed G at the
fixed point (closed shell). The Bethe–Salpeter equation is solved on the
bosonic Matsubara points of G itself, with no orbital energies and no
occupied–virtual split. `kernel` is `'static'` (the static W0) or `'bare'`
(v in its place); `screening` takes W0 from the RPA (`'rpa'`) or from the
response of the BSE itself, iterated to its fixed point (`'bse'`);
`dynamic=True` adds the frequency dependence of the screened interaction in
the kernel and in the closing of Σ to first order. `mirror=True` gives the
diagrams that are not their own mirror images full weight, which completes
the third order of the bare kernel; with a screened W0 part of what it adds
is already in the screening. This weight exists for the static part only, so
`mirror=True` and `dynamic=True` together are refused. The vertex correction
is held fixed while the scGW cycle converges, rebuilt from the converged G,
and so on until neither the energy nor the correction changes.
`Numerics(scgw_vertex=...)` holds the solver, the tolerances and the
truncations for larger molecules (`window`, `pair_tol`, `rows`, `line_rank`).
`checkpoint` names a file a stopped run resumes from (refused when the
molecule, basis, Hamiltonian, electron count, `method`, auxiliary basis or
grid level is another one), and `beta` the inverse temperature (its default
follows the gap; a larger one is closer to zero temperature):

```python
from pyscf import gto, scf
from src.SingleReference.GW.scgw import solve_qp_energy_scgw
from src.SingleReference.GW.scgw_vertex import ScGWVertex

mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='cc-pvdz')
mf = scf.RHF(mol).run()
out = {}
peaks, A, w, energy, mu = solve_qp_energy_scgw(
    mf, mol, 1, method='RI', auxbasis='cc-pvdz-ri',
    vertex=ScGWVertex(dynamic=True), out=out)
print(out['e_scgw'], energy, out['converged'])   # scGW, with the vertex, Ha
```

**Another self-energy in the scGW cycle** — any functional of G on the
imaginary axis can take the place of the vertex. Write
Δ[G] = Σ[G] − Σ^GW[G] as the `delta` method of a `SelfEnergyCorrection` and
pass an instance as `vertex=`; the Dyson equation, the chemical potential,
DIIS, the total energy, the peaks and the checkpoint are those of scGW.
Second-order exchange, complete:

```python
import numpy as np
from pyscf import gto, scf
from src.SingleReference.GW.scgw import solve_qp_energy_scgw
from src.SingleReference.GW.scgw_correction import SelfEnergyCorrection

class SecondOrderExchange(SelfEnergyCorrection):
    def delta(self, G_tau, inputs):                 # G(τ), (ntau, n, n), per spin
        B = inputs.three_index                      # (pq|rs) = Σ_P B[P,p,q] B[P,r,s]
        eri = np.einsum('Ppq,Prs->pqrs', B, B)
        back = -inputs.ir.reflect(G_tau)            # G(−τ) = −G(β−τ)
        sigma = [np.einsum('pmak,mn,kl,ab,nblq->pq', eri, g, g, b, eri, optimize=True)
                 for g, b in zip(G_tau, back)]
        return inputs.ir.to_matsubara(np.array(sigma), 'fermion')

mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='cc-pvdz')
mf = scf.RHF(mol).run()
peaks, A, w, energy, mu = solve_qp_energy_scgw(
    mf, mol, 1, method='RI', auxbasis='cc-pvdz-ri', vertex=SecondOrderExchange())
```

`needs = 'W0'` or `'W'` in the class asks for the screened interaction in
`inputs`; it comes from the build that gives Σ^GW, so it costs no second one.
Δ is rebuilt in every scGW iteration; `rebuild = 'converged'` holds it while
scGW converges, which saves builds of a small, expensive correction (the
vertex above does so). A large one does not converge that way: the chemical
potential swings between the band edges. Δ has to decay at large iω: a
static part is refused. A `checkpoint` is written when plain scGW has
converged, and then at the end, or after every build with
`rebuild = 'converged'`. One written by another correction starts a run and
does not change its result.

**GW density matrix** — `compute_gw_density_matrix` takes the same three routes
(`mode='casida'`, `'imagfrequency'`, `'space-time'`) and relaxes the orbitals
by the Z-vector or the linearized Dyson equation; see
[Density matrices](density-matrices.md#gw-density-matrix).

## The quasiparticle equation and the self-energies

Every route solves the diagonal quasiparticle equation of orbital p,

```math
\omega = \varepsilon_p + \langle p | \Sigma_x - v_{xc} | p \rangle + \mathrm{Re}\, \Sigma_c(\omega) ,
```

with $\varepsilon_p$ the mean-field orbital energy, $\Sigma_x$ the exact exchange and $v_{xc}$
the mean field's exchange-correlation potential (nothing is subtracted for a
Hartree-Fock start). The quasiparticle weight at the root is
$Z = 1 / (1 - \mathrm{d}\Sigma_c/\mathrm{d}\omega)$. The self-energy is a sum over the excitations of a
Casida problem, $\Sigma_c(\omega) = \sum_k |a_k|^2 / (\omega - \varepsilon_k - \ldots)$, and the
`selfenergy=` argument of `calc_qp_energy` chooses the amplitudes:

| `selfenergy=` | what it is | screening (`polarizability=`) | routes |
|---|---|---|---|
| `'GW'` (`'GW@RPA'`) | the GW self-energy, W from the RPA | always RPA | all |
| `'GW@BSE'` | GW with W from the BSE excitations (RPA-screened exchange) | BSE | Casida, and the grid subspace on `'space-time'` |
| `'GW@TDHF'` | GW with W from TDHF excitations (bare exchange) | TDHF | Casida |
| `'GWGammaInf'` | GW with a vertex correction (the Gamma-infinity vertex) | RPA, BSE or TDHF | Casida, and the grid subspace on `'space-time'` |
| `'PSD1'`, `'PSD2'`, `'PSD4'` ... `'PSD9'` | the PSD family of vertex-corrected self-energies, sums over singlet excitons (PSD2, 4, 7 and 9 add a triplet-exciton sum); `'PSD3'` is not implemented and is refused | as GWGammaInf | Casida |

A list of names computes several in one call. The `polarizability=` values
`'CCSD'` and `'CCSDT'` replace the Casida polarizability by an EOM-CC one
(G0W@CC of Lewis and Berkelbach) on a separate spin-orbital path.
Plain `'GW'` keeps RPA screening whatever `polarizability` says. A
combination the route does not implement is refused with the name of the
route that does; no route substitutes a neighbouring one.

## Routes and continuations

`mode=` picks how the response is built and `continuation=` how the
self-energy reaches the real axis. `MODE_CONTINUATIONS` in
`src/SingleReference/GW/qp_energy.py` is the table of valid pairs; the first
entry is the default.

| `mode=` | `continuation=` | note |
|---|---|---|
| `'casida'` | `'spectral'` | Lehmann sum at w + i eta, `eta` 1e-3 Ha unless given |
| `'imagfrequency'` | `'pade'`, `'cd'` | `eta` is refused: nothing is broadened |
| `'space-time'` | `'pade'`, `'cd'`, `'laplace'`, `'sop'` | `'laplace'` is defined below the particle-hole gap only; `'sop'` for valence states |

`'pade'` returns no pole strength Z and has no analytic gradient. Contour
deformation (`'cd'`) and its Laplace and pole-model variants carry both. An
evGW loop runs only its mode's default continuation, so `'cd'`, `'laplace'`
and `'sop'` are refused there. `spin_channel='alpha'` or `'beta'` names the
channel of an unrestricted reference. `state=` takes `'homo'`, `'lumo'`, an
orbital index or a list of indices.

## Numerical settings of the GW routes

All sit in `Numerics` ([BSE](bse.md#running-it) shows the pattern). Defaults
are those of the code on this page's version.

| section | field | default | meaning |
|---|---|---|---|
| `quadrature` | `ntau_gw` | 24 | imaginary-time points of the contour-deformation self-energy |
| | `npade` | 16 | Pade points of the continuation |
| | `ntau_st`, `nfreq_st` | `'auto'` | space-time tau and chi0 frequency points, sized from the spectrum |
| | `tau_target` | 1e-10 | accuracy the automatic time grids are sized for |
| `imagfreq` | `nfreq` | 20 | frequencies of the imaginary-frequency route |
| `qp` | `n_poles` | 12 | poles of the sum-over-poles model |
| | `residue_route` | `'sop'` | how the residues of the production surfaces are taken |
| | `switch` | (0.03, 0.1) Ha | switch of the coupled quasiparticle pairs |
| | `f_ov`, `static_update` | `'none'` | the window problem described above |
| `evgw` | `tol` | 1e-5 Ha | largest eigenvalue change at convergence |
| | `max_cycle` | 30 | |
| | `diis_size`, `diis_start`, `damping` | 8, 2, 0.0 | acceleration |
| `qsgw` | `tol`, `dm_tol` | 1e-5 Ha, 1e-6 | frontier-eigenvalue and density change |
| | `max_cycle` | 30 | |
| | `diis_size`, `mixing_lambda` | 10, 0.3 | |
| | `flow` | 100 Ha^-2 | SRG flow of the regularized self-energy; `None` is Kotani's mode A |
| | `eta` | 1e-3 Ha | broadening of the static self-energy's denominators |

A change goes in with `Numerics(evgw={'tol': 1e-6})`. The code refuses
unknown field names.

## Quasiparticle windows, A_sw and mode B

The surfaces and the staged runs ([Analytic nuclear
gradients](gradients.md), [Quasiparticle schemes](quasiparticle-schemes.md)) solve a window of orbitals
explicitly and shift the rest. `Numerics(qp=...)` holds the choices:

- `window='admitted'` (default), `'all'`, or orbital indices: the explicitly
  solved set. Admitted means the orbitals for which the pole model's
  condition holds on the reference spectrum.
- `hamiltonian=True` (default): orbitals within `degeneracy_tol` (1e-4 Ha)
  of each other form a group, solved as one quasiparticle Hamiltonian
  instead of one root per orbital. This is the group part of the scheme
  A_sw.
- `switch=(0.03, 0.1)`: two units whose quasiparticle gap is below the first
  number are coupled by the off-diagonal elements of Sigma_c, the coupling
  falls to zero at the second; the pair is followed as one unit along a walk.
- `offdiagonal_at='mu'` (default) is mode B of Kotani, van Schilfgaarde and
  Faleev (Phys. Rev. B 76, 165106 (2007)): the off-diagonal elements take
  Sigma_c at the mean field's mid-gap, where the pole model converges, and
  the diagonal at the orbital's own root. `ks_block` merges two Kohn-Sham
  orbitals that are nearly degenerate into one problem at the mean of their
  roots. Mode A (the elements at each unit's own roots) is retired.
- `outside_scissor='tiers'` or `'curve'`, `beyond_reach='explicit'` or
  `'outside'`: orbitals outside the window take a frozen shift, by
  tier or by a curve through the explicitly solved ones; a member the pole
  model stops admitting either stays in on the explicit residues or leaves
  for the curve. The production runs use `'curve'` and `'outside'`. On the
  continued self-energy (`continued_points`) this holds for an admitted set
  only; a set declared as `'valence'` or `'all'` is solved whole.
- `QP_SCHEME_D` (`src.Base.numerics.numerics`) is the older diagonal scheme: every orbital
  its own root, nothing coupled.

## Fully self-consistent GW on finite-temperature grids

`src/SingleReference/GW/scgw.py` holds scGW: G and Sigma iterated on
intermediate-representation (IR) grids until Sigma and F = h + 2J - K of
the density agree. One cycle is

```math
\begin{gathered}G(i\omega) \to G(\tau) \to \chi(\tau) \to \chi(i\omega) \to W(i\omega) \to W(\tau) \to \Sigma(\tau) = G(\tau) W(\tau) \to \Sigma(i\omega) \\
G(i\omega) = \left[ (i\omega + \mu) - F - \Sigma(i\omega) \right]^{-1} ,\end{gathered}
```

with mu adjusted so that the density integrates to the electron count. A
fermionic grid holds G and Sigma and a bosonic one chi and W, both at the
same inverse temperature and cutoff (`beta`, `omega_max`, derived from the
orbital energies unless given). The Coulomb interaction is the ISDF fit
(`method='ISDF'`) or a plain three-index RI tensor (`method='RI'`, needs
`auxbasis`). DIIS on (Sigma, F) accelerates it. After convergence Sigma is
continued to the real axis by Pade, and the quasiparticle energies are the
peaks of the spectral function A(w) = -Tr Im G(w) / pi. The total energy is
the Galitskii-Migdal energy of the converged G and Sigma.

```python
from pyscf import gto, scf
from src.SingleReference.GW.scgw import solve_qp_energy_scgw

mol = gto.M(atom='O 0 0 0.117; H 0 0.757 -0.469; H 0 -0.757 -0.469',
            basis='cc-pvdz', verbose=0)
mf = scf.RHF(mol).density_fit(auxbasis='cc-pvdz-ri').run()
qpes, A, w_real, e_gm, mu = solve_qp_energy_scgw(
    mf, mol, mol.nelectron // 2, method='RI', auxbasis='cc-pvdz-ri')
print(e_gm, mu)            # Galitskii-Migdal energy and chemical potential, Ha
```

`save_file=` writes the converged quantities for a restart (`ref_file=`
redoes the real-axis step from them with another broadening `eta`).
See [Finite temperature](finite-temperature.md) for the grids.
