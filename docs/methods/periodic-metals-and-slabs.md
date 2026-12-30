# Metals, slabs and molecules on surfaces

This page builds on [Crystals: RPA, GW and BSE with k-points](periodic.md). It explains
what is different in a metal and in a slab, a layer that repeats in two directions with
vacuum on both sides.

## What is different in a metal

Levels cross the Fermi level, so some are partly filled, and electrons can move at almost
no cost in energy. This has three consequences:

- **Use Fermi smearing**, pyscf's `smearing_(mf, sigma, method='fermi')`. `sigma` is the
  temperature kT in Hartree. The terms below need a temperature. With another smearing
  the code leaves them out and warns.
- **Energies are measured from the Fermi level**, and the quasiparticles have a Fermi
  level of their own. Use `quasiparticle_levels`, which finds it.
- **The k-mesh has to resolve the Fermi surface.** No number from one mesh bounds the
  error; compare two.

## Levels relative to the Fermi level

- The quasiparticles have a Fermi level of their own. Measured from that of the
  mean field, the energies of `qp_energy_thc` and `qp_energy_g0w0` are off by some
  eV: 2 eV for aluminium on 4x4x4. `quasiparticle_levels` finds it and gives the
  levels relative to it:

  ```python
  import numpy as np
  from pyscf.pbc import dft, gto
  from pyscf.pbc.scf.addons import smearing_
  from src.SingleReference.Periodic.pbc_quasiparticle_mu import quasiparticle_levels

  cell = gto.M(a=2.025 * (np.ones((3, 3)) - np.eye(3)), atom='Al 0 0 0',
               basis='gth-szv', pseudo='gth-pbe', verbose=0)
  mf = dft.KRKS(cell, cell.make_kpts([3, 3, 3]), xc='pbe').density_fit()
  mf = smearing_(mf, sigma=0.02, method='fermi').run()
  got = quasiparticle_levels(mf, {0: [0, 1]}, alpha=12)      # levels 0 and 1 at the first k-point
  print(got.energies, got.weights)                           # E - mu (Ha) and pole strengths
  print(got.mu, got.shift, got.spread)
  ```

- All levels of G move by the shift of the Fermi surface, which is found from the
  electron number of the shifted quasiparticles. All levels are solved, so one that
  crosses the Fermi level, as a d level can, is counted where it ends. A constant in the self-energy,
  such as the largest part of the missing q -> 0 term, then drops out of E - mu.
- `spread` is how much the shift differs over the Fermi surface. A Fermi level
  not known to 0.05 eV is flagged.
- The equation of one level can have several solutions, and the one of largest pole strength Z up to 1 is
  returned. If none with Z above 0.5 is among them, one of Z between 1 and 2 is taken before a satellite: the continuation of a metal's
  self-energy can lift the Z of a quasiparticle above 1. `qp_energy_thc` does the same for a metal. For a system with a gap,
  unless `head=True`, and in the one-shot GWGammaInf the bound on Z stays 1. With a gap and smearing a Z above 1 can occur too, and is
  returned where the equation has no other solution.
- **A level returned with Z well above 1 comes from a poor continuation**, and the flag `z_outside` names it. For the lowest level of
  aluminium, Z = 1.7, interpolation points and density-fitted integrals differ by 0.6 eV.
- The flag `pbc_qp_second_root` names the levels where a small change can put another solution in the place of the one returned,
  and `second_roots` of the result holds the others (E - mu, Z). Common far from the Fermi level of a metal,
  where a level can then jump by many eV. On seeing it:
  - Do not use the energy of that level, and do not compare it between two geometries or meshes, before the choice is settled. Its
    `continuation` is no error bar for it.
  - Look at both solutions. One far from the level of the mean field with a small Z, beside one near it whose Z is close
    to 1 or just above, is a satellite.
  - Repeat with another `alpha`, or with the other route. A solution that stays is one of the self-energy, one
    that goes was made by the continuation. For a small cell `pbc_self_energy.qp_energy_g0w0` needs no continuation
    and lists all solutions.
- **Usable:** levels of a bulk metal within about 3 eV of mu, as far as the mesh
  itself is converged. **Not usable:** `mu` itself and work functions, and without
  `head=True` all levels of a metal slab: `mu` can be wrong by tens of eV there.

`examples/35_metal_quasiparticles.py` prints these levels and the eigenvalues of the
quasiparticle Hamiltonian of the next section for aluminium:

```text
levels at the first k-point, relative to the Fermi level:
  band 0: PBE  -11.717 eV   G0W0  -12.445 eV   pole strength 0.726
  band 1: PBE   13.623 eV   G0W0   13.415 eV   pole strength 0.712
Fermi level of the quasiparticles moved by 3.875 eV, known to 0.028 eV
eigenvalues of the quasiparticle Hamiltonian there / eV: [-12.445  13.411  13.424  13.436]
RPA part of the grand potential at this temperature: -0.06279 Ha per cell
flags raised: ['electron_count_differs', 'pbc_gw_no_head', 'pbc_qp_continuation']
```

How to read it: the quasiparticle correction is 0.7 eV for the lowest band. The three
upper eigenvalues belong to one threefold level; their spread of 0.025 eV shows the error of
the continuation from the imaginary axis, which the flag `pbc_qp_continuation` announces for
levels far from the Fermi level. `electron_count_differs` appears because 27 k-points with three
electrons each make an odd number, which the occupations do not match, and
`pbc_gw_no_head` because a three-dimensional metal has no term at zero momentum here.

## The quasiparticle Hamiltonian between the bands

- `quasiparticle_hamiltonian` gives a static Hermitian matrix H(k) between all bands,
  for a metal and for a system with a gap. It is mode B of Kotani, van Schilfgaarde
  and Faleev (Phys. Rev. B 76, 165106 (2007)): each level has its own quasiparticle
  energy on the diagonal, and between bands Sigma_c is taken at the Fermi level. A
  level of a molecule mixes with the bands of a surface only through these elements.
  With `mf` of the example above:

  ```python
  from src.SingleReference.Periodic.pbc_qp_hamiltonian import quasiparticle_hamiltonian

  h = quasiparticle_hamiltonian(mf, alpha=12)
  print(np.linalg.eigvalsh(h.matrix[0]))     # E - mu (Ha) at the first k-point, bands mixed
  ao = h.in_ao()                             # <mu|H - mu|nu> in the atomic orbitals, to project on fragments
  ```

- A mean field without smearing has to have a gap. There `head=True` adds the q -> 0
  term, with `exxdiv='ewald'` for a crystal and `coulG_fn=make_coulG_slab(cell, kmesh)`
  for a slab. The term is on the diagonal alone. The Fermi level is the middle of the
  gap; for diamond on 3x1x1 another place in the gap moves the elements between bands by
  up to 24 meV and the eigenvalues within 15 eV of the gap by 1 meV.
- All of it comes from one build of the self-energy.
- In one-shot G0W0 the coupling between two levels does not contain their pole strength,
  while the levels themselves do. Two strongly coupled levels that lie within a few mHa of
  each other in the mean field, such as a level of a molecule and a band of the metal under
  it, are therefore split too far, and their energies jump where the two become equal.
  Compare such a pair with care, and do not follow its levels along a path.
- `spread` says how well each eigenvalue is known with respect to the step to the
  Fermi level. `at_own_energy` estimates what each element between bands would change by
  if it were taken at the energy of its two levels: the error of mode B for a level far
  from the Fermi level that is a strong mixture, such as that of an adsorbate in a band.

## What the response of a metal contains

- `pbc_occupations` builds the response from occupation-weighted ordered
  pairs instead of a fixed occ/virt partition. The periodic polarizability,
  Casida blocks, W and Σ_c all use it, for insulators and metals alike. It
  stays Hermitian for any occupation that is monotone in energy — verified,
  not assumed.
- `sigma_c_matsubara_thc` builds the self-energy on a fermionic Matsubara
  grid, via the same intermediate-representation sampling used in
  [Finite temperature](finite-temperature.md) (Shinaoka et al., PRB 96,
  035147; Li, Wallerberger, Chikano, Yeh, Gull, Shinaoka, PRB 101, 035144).
- QP energies are solved for their root, never linearized — linearization is
  unstable near a Fermi surface.
- Levels that are filled equally do not respond to a field that oscillates, but
  they do respond to a static one, with -df/de. This static Fermi-surface term is
  in the static screening of the BSE and in the G0W0 self-energy of both
  factorizations, `rpa_ecorr_thc(route='time')` included.
- In the static screened interaction, and only there, a level filled by less than 0.01
  electrons counts as empty, and one filled to within 0.01 as full, with a smooth
  passage (`pbc_occupations.screening_occupation`). A Fermi function has no end: a flat level
  of a molecule well above the Fermi level of a metal would otherwise screen its own charge. A
  constant density of levels keeps its response. It changes the numbers of every metal, those of
  the static screening of the BSE too. How much, for fcc aluminium (PBE, gth-szv, on meshes that are **not
  converged**, so this is the size of the change and says nothing about the accuracy):
  - One-shot G0W0 levels within 3 T of the Fermi level, relative to it, on 4x4x4: by up to 0.1, 0.3 and
    3.3 meV at a temperature T of 0.005, 0.01 and 0.02 Ha. Farther away by up to 16 meV, and on 3x3x3 by up
    to 37 meV. These are over interpolation points.
  - Over density-fitted integrals (`route='gdf'`) a level far from the Fermi level can move by more: by up to 0.4 eV
    on 3x3x3 at 0.01 Ha. On 5x1x1 at 0.02 Ha the lowest level, 21 eV below the Fermi level, moves by 0.2 eV, to -23.1 eV.
    Its equation has another solution at -45.6 eV, a satellite. Where such a solution can come in the place of the one
    taken, the flag `pbc_qp_second_root` names the level
    ([above](#levels-relative-to-the-fermi-level)).
  - The self-energy at the lowest Matsubara frequency, on 5x1x1 at 0.02 Ha: by up to 47 meV for a level and
    3.5 meV between bands. One-shot G0W0 and the first step of k-point scGW differ by this much: scGW makes its
    screening from the Green's function, which keeps the Fermi function.
- The self-energies hold the thermal population of the excitations.
- Still missing, with a warning: the static term in the vertex self-energy, and
  the q -> 0 term of the screened interaction, which only a metal slab
  has ([below](#a-metal-slab)). In a metal 1/eps is zero there, so **BSE energies and absolute levels of a metal are not converged
  numbers** on a single k-mesh.

## Slabs

A slab is a pyscf cell with `dimension=2`. pyscf drops the divergence of the
two-dimensional Coulomb interaction at zero momentum; give every call the kernel of
`make_coulG_slab`, which puts back what the k-mesh misses. The modules are
`pbc_slab_limit`, `pbc_rpa_damping`, `pbc_smallq` and `pbc_solvent_screening`.

- `pbc_slab_limit.make_coulG_slab(cell, kmesh)` is the Coulomb kernel to use for
  a slab (`cell.dimension = 2`). The interaction diverges as 2π/q, and pyscf drops
  the divergence. This kernel puts in its place what the sum over the k-mesh
  misses, for every pair of heights. Its exchange has the constant of
  `exxdiv='ewald'`. The slab must be thinner than half of the cell height, and the
  supercell of the k-mesh not much longer than wide. The kernel belongs to one
  k-mesh and one cell, its height included: make a new one for another.
- The exchange between electron and hole at zero total momentum is no sum over the
  k-mesh. It takes the limit of the kernel, which `build_dfintegrals_coulG`
  and `build_dfintegrals_screened` put into the integrals as a second set of factors.
- That is the bare interaction. The screened one of a slab with a gap lacks the
  screening of the divergence, an error that falls as 1/N_k once 2π a R is small, with a
  the polarizability of the layer (in bohr; 1 + 2π a q is its dielectric function)
  and R the radius of the Brillouin-zone cell around q = 0. The gap of G0W0 is too
  large without it, and the run warns. `head=True` adds it, off by default:

  ```python
  kernel = make_coulG_slab(cell, kmesh)
  levels = qp_energy_thc(cell, mf, alpha=20, coulG_fn=kernel, head=True)      # mf with exxdiv='ewald'
  ```

  The polarizability is extrapolated from the smallest transfers of the mesh, for
  each frequency, along each direction that the crystal tells apart. In
  `KPointBSE.from_integrals(..., head=True)` the same term, at zero frequency, takes
  the binding that is too strong without it off every exciton, with the
  integrals of that kernel or of `build_dfintegrals_screened`. A metal slab has
  another term ([next section](#a-metal-slab)). Refused is the spectral route `qp_energy_g0w0`, whose sum over excitons
  does not have the poles of this term.
- `pbc_rpa_damping` is the alternative: an AUTO Fermi-Dirac damped Coulomb kernel
  (Förster et al., JCTC 2025, 21, 9347), which also removes the Γ-point divergence
  pyscf's bare kernel has for `cell.dimension < 3`. The damping radius tracks
  the k-grid's Nyquist radius, so it vanishes as the mesh is refined;
  `check_low_dim_support` verifies the damping range still fits the vacuum
  that the thickness of the slab leaves.
- `pbc_smallq` gives the 2D small-q physics a metallic slab needs, instead of
  a 3D Drude head — Stern's constant 2D polarizability (PRL 18, 546 (1967)).
- `pbc_solvent_screening` embeds a dielectric environment around the slab
  (electrolyte, a metal electrode, or both) as a rank-two update to the RI-V
  metric — the periodic form of Duchemin, Jacquemin and Blase, J. Chem.
  Phys. 144, 164106 (2016). RPA, W, BSE and Σ_c all pick up the screening
  through the same `L`. See `examples/18_periodic_slab_gw.py`.
- The environment and the bare interaction are both long-ranged, so
  `build_dfintegrals_screened` takes the kernel of `make_coulG_slab` and refuses
  a damped one. The image-charge shift of a level then holds its part at zero
  in-plane momentum, which is most of it on small cells and coarse k-meshes.

## A metal slab

`pbc_slab_metal`, `pbc_fermi_velocity`.

- Electrons at the Fermi surface screen a slowly varying charge completely at zero
  frequency and hardly at any other, with the change inside the Brillouin-zone cell
  around q = 0. The screened interaction there is therefore made at many momenta
  and averaged. `head=True` does this in `quasiparticle_levels` and in
  `quasiparticle_hamiltonian`, between the bands as well:

  ```python
  kernel = make_coulG_slab(cell, [6, 6, 1])                   # cell.dimension = 2, mf with Fermi smearing
  got = quasiparticle_levels(mf, {0: [0, 1]}, coulG_fn=kernel, head=True, alpha=24)
  print(got.screening.drude, got.screening.drude_levels)       # Drude weight, and that of this mesh
  ```

- It needs a functional without exact exchange. `route='gdf'` has it too, from
  density-fitted integrals: slower, and the way to check the interpolation points.
- The Bethe-Salpeter equation has the same average in its static W, over points and from
  integrals, for the same mean fields. Give it the levels that go with it, those of
  `quasiparticle_levels` with `head=True`:

  ```python
  w = static_interaction(mf, coulG_fn=kernel, head=True, alpha=24)
  bse = KPointBSE.from_points(w, energies=levels, spin='triplet')     # levels: (k-points, bands) in Ha
  ```

- `got.screening` says how the mesh does. `drude` is the Drude weight that a long wave
  finds, `drude_levels` that of the few levels which lie at the Fermi surface of this mesh; their
  response is scaled by the ratio. The further the two are apart, the coarser the
  mesh. **The real test is a second k-mesh:** no number from one mesh bounds the error.
- A mesh needs levels near the Fermi level. With few of them on a coarse mesh at a narrow
  smearing, the static screening does not fit that at the other frequencies, and every
  level goes wrong. The run warns, and stops where the misfit is large: take a
  finer mesh or a wider smearing. A slab whose gap is wide against the smearing is
  refused: its term is that of an insulator (above).
- A level that does not move with k and lies at the Fermi level is flagged. That can be
  a level of a molecule, and how much of it screens at zero frequency depends on the smearing.

`examples/36_metal_slab.py` shows this for a square layer of hydrogen atoms, a model
metal, on a mesh that is too coarse for converged numbers. It takes a few minutes:

```text
energies relative to the Fermi level / eV
 k-point      LDA  head=False  head=True  uncertain by
       0   -5.752     -16.538     -5.812        12.861
       1   -3.165      -5.317     -2.997         0.024
       2    1.659       5.619      1.348         0.291
       5   -0.541      -2.211     -0.497        10.024
Drude weight of a long wave 0.842, of the levels at the Fermi surface of this mesh 0.884
flags raised: ['pbc_qp_continuation', 'pbc_qp_mu_uncertain', 'pbc_qp_second_root', 'pbc_slab_transitions_negative']
```

Without `head=True` the levels are wrong by up to 11 eV. With it they stay within 0.3 eV of
the mean field here. The last column is how far different fits of the self-energy put
the level apart (`got.continuation`). At the k-points 0 and 5 one of the fits finds
another solution, more than 10 eV away: such a level needs a finer mesh before you trust
it. The flag `pbc_qp_second_root` says that a small change could put another solution in
the place of the one returned ([above](#levels-relative-to-the-fermi-level)). The two Drude weights differ by 5 %.

## A molecule on a metal

**An excitation of a molecule on a metal** has no block of its own in orbitals split
into filled and empty ones. `src.fragments.metal_diabats` makes it from orbitals
localized over all bands, and `src.fragments.spectral_fold` folds in every other pair
as a function of energy:

  ```python
  import warnings
  import numpy as np
  from pyscf.pbc import dft, gto
  from pyscf.pbc.scf import addons
  from src.fragments.metal_diabats import MolecularOrbitals, metal_diabats, molecular_pairs
  from src.fragments.spectral_fold import spectral_fold
  from src.SingleReference.Periodic.pbc_bse_action import static_interaction
  from src.SingleReference.Periodic.pbc_bse_operator import KPointBSE

  warnings.simplefilter('ignore')
  ladder = [('H', (1.1 * i, y, 0)) for y in (0, -1.3) for i in range(3)]
  cell = gto.M(a=np.diag([3.3, 16.0, 12.0]), atom=[('H', (0, 2.0, 0)), ('H', (0, 2.75, 0))] + ladder,
               basis='gth-szv', pseudo='gth-pade', verbose=0)
  mf = dft.KRKS(cell, cell.make_kpts([4, 1, 1]), xc='lda,vwn').density_fit()
  mf = addons.smearing_(mf, sigma=0.03, method='fermi').run()

  bse = KPointBSE.from_points(static_interaction(mf, alpha=12, ke_cutoff=30), energies=mf.mo_energy)
  orbitals = MolecularOrbitals.from_mf(mf, [[0, 1], list(range(2, 8))])
  pairs = molecular_pairs(orbitals, bse.pairs.transitions)
  diabats = metal_diabats(bse, orbitals, pairs, 1)
  e = diabats.energies[0]
  fold = spectral_fold(bse, diabats.p, omega0=e, cutoff=e + 0.5, edge=0.2, energies=[e], eta=0.03)
  print(pairs.norms, diabats.energies, fold.levels)
  ```

- After some lines of progress it prints `[0.994656] [0.494827] [0.494824]`: the norm, the
  energy of the excitation by itself and that with all other pairs folded in, in Hartree.
- Look at the norm first. It is what the Pauli principle leaves of the excitation, 1 for
  a molecule by itself; below 0.95 the flag `'molecular_pair_blocked'` is raised.
- The width needs a k-mesh fine enough for the broadening. The example has four k-points
  and shows the calls, not a converged width: it raises `'broadening_not_converged'`.
- The atoms of the molecule may be written in different images, as in coordinates that
  were wrapped into the cell. A molecule bonded to its own image is refused.
- Quasiparticle levels handed in as `energies` may differ between k and -k by the error of
  their continuation: the operator takes their mean. The diabats are refused beyond that.
- Without a gap no charge-transfer state is a diabat of its own. They stay among the
  pairs that are folded in.
