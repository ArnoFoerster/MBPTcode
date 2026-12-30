# BSE

The Bethe-Salpeter equation (BSE) gives neutral excitation energies, the
optical spectrum of a molecule, on top of a GW calculation. GW supplies the
quasiparticle energies, which set the energy of each electron-hole pair; the
BSE then lets the electron and the hole attract each other through the
screened Coulomb interaction W, which binds them into an exciton.

## Running it

```python
from pyscf import gto, dft

from src.Base.numerics.numerics import Numerics
from src.SingleReference.BSE.solve import solve_bse_isdf

mol = gto.M(atom='O 0 0 0.117; H 0 0.757 -0.469; H 0 -0.757 -0.469',
            basis='cc-pvdz')
mf = dft.RKS(mol, xc='pbe0').density_fit(auxbasis='cc-pvdz-jkfit')
mf.kernel()

numerics = Numerics(isdf={'level': 'G1'}, bse={'nroots': 5})
omega, X, Y, info = solve_bse_isdf(mf, mol, mol.nelectron // 2,
                                   numerics=numerics)
```

`omega` holds the excitation energies in Hartree, `X` and `Y` the excitation
and de-excitation amplitudes of each root.

Every numerical choice comes in through one `Numerics` object
(`src.Base.numerics.numerics`): here the interpolation grid of the ISDF fit,
named by its accuracy level (`'G1'` keeps the three lowest roots within
8 meV of `solve_bse_df`; `'G2'` and `'G3'` are tighter), and the number of
roots. There is no default grid: a call that names none is refused.

Two functions solve the same equations and differ only in how the Coulomb
interaction is represented:

| function | interaction | use it for |
|---|---|---|
| `solve_bse_isdf` | interpolative separable density fitting (ISDF) | large molecules; the GW step then scales cubically |
| `solve_bse_df` | pyscf's own density fitting | smaller molecules, or as a reference |

`spin='triplet'` gives triplet excitations instead of singlets, and
`tda=True` the Tamm-Dancoff BSE (B = 0). `solve_bse(mf, solver=...,
integrals=...)` reaches the same drivers and the dense route from one call.
All three live in `src/SingleReference/BSE/solve.py`.

## Which GW

By default the quasiparticle energies come from G0W0 on the mean-field
orbitals. `self_consistency='evGW'` iterates the GW eigenvalues to self
consistency first and uses them both for the pair energies and for W. If you
pass your own quasiparticle energies with `qp=`, `screen_at` says whether W is
built from them (`'qp'`) or from the mean field (the G0W0 convention, the
default).

## How the equations are solved

The BSE matrix is never built. A Davidson iteration only ever needs the
matrix applied to a few trial vectors, and the factorized interaction makes
that product cheap. A few points the user may want to know:

- **Convergence.** The Davidson divides each correction by an estimate of the
  matrix diagonal. By default this estimate includes the electron-hole
  attraction, which usually needs noticeably fewer iterations;
  `Numerics(bse={'preconditioner': 'bare'})` uses the plain pair energies.
  Both give the same roots. A root that does not converge within the cycle
  cap is kept, warned about and named in `info['davidson_flags']`
  ([Warnings, flags and refusals](../warnings.md)).
- **Lowest roots.** The iteration starts from the orbital pairs with the
  lowest energies. In a symmetric molecule none of them may have the symmetry
  of the lowest state, and the solve then converges to higher states. Every
  solve that starts from scratch therefore looks for a lower root once more:
  the Tamm-Dancoff solve outside the space of the roots it found, the full
  problem by counting the roots below its highest one. The search starts from
  random vectors, so it is a strong test and no proof; one that does not
  finish is named `'davidson_unconfirmed'`.
- **Stability check.** The BSE as solved here assumes that the ground state is
  stable. With `probe=True` the code checks this after the solve and refuses
  the roots if the reference is unstable, the usual situation for some
  triplets on top of Hartree-Fock. The stand-alone drivers skip the check
  unless called with `probe=`, since on a large DF run it can cost more than
  the solve; the gradient chains run it after every full-BSE (not
  Tamm-Dancoff) matrix-free solve, as `Numerics(bse={'probe': ...})` says
  (True by default, `'sign'` to prove only the sign, False to skip).
- **Memory and parallel runs.** The Davidson keeps as many trial vectors as
  the available memory allows. Under MPI the trial vectors are split over the
  ranks; the roots agree with a serial run to within the convergence
  tolerance.
- **Starting from the last geometry.** Along a geometry optimization,
  consecutive solves are nearly the same problem. An `ExcitedStateChain`
  therefore starts each matrix-free solve from the roots of the last geometry
  the walk accepted, carried into the new orbitals through their overlap, so
  sign flips and rotations of degenerate orbitals do not spoil the guess
  (`chain.davidson_warm_start`, a `DavidsonWarmStart`; set it to None to
  solve every geometry cold). It changes how many iterations a solve takes,
  not the roots it converges to; a step larger than 0.5 Bohr starts cold.
  A warm solve is not checked for a lower root, so it starts only from roots
  that were: after a solve that left a root unconverged or unconfirmed, or
  from a saved chain that does not say its roots were checked, the next solve
  does not take them as its start.

## The equations

For a closed-shell reference the excitation energies omega and amplitudes
(X, Y) solve the Casida-type problem

    [ A  B ] [X]         [ 1  0 ] [X]
    [ B  A ] [Y] = omega [ 0 -1 ] [Y],

    A = diag(e_a - e_i) + kappa K_x - W_direct
    B = kappa K_x - W_cross

where `diag(e_a - e_i)` holds the quasiparticle pair energies, `K_x` is the
bare electron-hole exchange (ia|jb), `kappa = 2` for singlets and `0` for
triplets, and the W terms are the statically screened interaction (the RPA
screening at zero frequency, built once) contracted over the occupied pair
and the virtual pair in A, and across them in B. Setting B to zero is the
Tamm-Dancoff BSE. The screened term does not depend on the spin. The
solution is normalized so that <X|X> - <Y|Y> = 1, and `omega` comes back in
Hartree, ascending.

## The routes

`solve_bse(mf, mol=None, nocc=None, numerics=None, solver='davidson',
integrals='isdf', qp='G0W0', spin=None, self_consistency='G0W0',
screen_at='mean-field', **route_kwargs)` is the one front end. Two choices
select the route:

| `solver=` | what it does |
|---|---|
| `'davidson'` | never forms A or B; the lowest `bse.nroots` roots from a matrix-free product on a three-index factor |
| `'dense'` | builds A and B and diagonalizes, the whole spectrum at O(N^6) time and O(N^4) memory; `nroots=None` asks for all of it |
| `'auto'` | dense while the (A, B) pair fits the memory bound, Davidson above it; `info['solver']` reports what ran |

| `integrals=` | the interaction |
|---|---|
| `'isdf'` | the separable factorization's own three-index factor, the only cubic-scaling screening |
| `'df'` | pyscf's density-fitted factor in the mean field's auxiliary basis |
| `'full'` | the four-index (pq|rs) tensor, no fitting error |

Five of the six pairs run; Davidson with `'full'` is refused (a code that
can hold the four-index tensor can hold A and B). The quasiparticle diagonal
comes from the matching GW route (space-time GW on the ISDF factors for
`'isdf'`, the Casida GW for `'df'` and `'full'`), so a route is one level of
theory throughout. For the two three-index routes the auxiliary basis should
fit the Coulomb metric (`<basis>-jkfit`): the direct term contracts (ij|ab),
which the MP2 set `<basis>-ri` was never fitted for. On water in cc-pVDZ the
fitting error of the lowest excitation is 0.7 meV in `-jkfit` and 24 meV in
`-ri`.

## Spin, kernel and diagonal

- `spin='singlet'` (default) or `'triplet'` on a closed-shell reference.
  Triplets carry no oscillator strengths: their entries are `None`.
- On an unrestricted (UHF/UKS) reference `spin` is `'conserving'` (default,
  Ms unchanged), `'flip_up'` or `'flip_down'`. `nocc` is not given there,
  and evGW and `screen_at` are restricted-only.
- `qp='G0W0'` (default) puts the route's own G0W0 energies on the diagonal;
  an array of energies is used as given; `qp=False` or `None` solves
  BSE@mean-field.
- `tda=True` is the Tamm-Dancoff BSE on every solver.
- `self_consistency='evGW'` converges the GW spectrum first.
  `screen_at='mean-field'` (default) or `'qp'` says which spectrum builds W
  when `qp` is an array.

## What comes back

`(omega, X, Y, info)`. `info` holds on every route: `eps` and `eps_mf` (the
diagonal used and the mean field's), `W_aux` (the static screened
interaction in the auxiliary basis), `min_eig_amb` (the lowest eigenvalue
of A - B, `None` if the stability probe did not run), `evgw`, `timings`,
`solver`, `integrals`, `davidson_flags`, and, for a singlet,
`oscillator_strength` and `transition_dipole` per root in the length gauge.
Keys a route cannot fill are present and `None`.

## Settings (`Numerics(bse=...)`)

| field | default | meaning |
|---|---|---|
| `nroots` | 5 | roots wanted; `None` is the whole spectrum, dense only |
| `conv_tol` | 1e-8 | Davidson residual |
| `preconditioner` | `'screened'` | `'bare'` divides by the plain pair energies |
| `guess_factor` | 2 | starting vectors per root |
| `probe` | `True` | the (A - B) stability probe of the gradient chains: `True`, `'sign'` or `False` |
| `solver` | `'auto'` | the Casida eigensolver of the chains: `'auto'`, `'dense'`, `'davidson'` |
| `track` | `None` | follow the state by its index; `'overlap'` or `'anchor'` follow its Casida vector |

A Davidson root that does not converge is returned, warned about and named
in `info['davidson_flags']`; `refuse_unconverged=True` on `solve_bse_isdf`
and `solve_bse_df` raises instead.

## A small comparison: dense and Davidson, singlet and triplet

```python
from pyscf import gto, scf

from src.Base.numerics.numerics import Numerics
from src.SingleReference.BSE.solve import solve_bse

mol = gto.M(atom='O 0 0 0.117; H 0 0.757 -0.469; H 0 -0.757 -0.469',
            basis='cc-pvdz', verbose=0)
mf = scf.RHF(mol).density_fit(auxbasis='cc-pvdz-jkfit').run()
numerics = Numerics(bse={'nroots': 3})

for spin in ('singlet', 'triplet'):
    for solver in ('dense', 'davidson'):
        omega, X, Y, info = solve_bse(mf, solver=solver, integrals='df',
                                      spin=spin, numerics=numerics)
        print(spin, solver, omega * 27.2114)     # the three lowest roots, eV
```

The two solvers agree within the Davidson residual. `examples/11_bse_davidson_vs_dense.py`
runs the same comparison on three integral flavours.
