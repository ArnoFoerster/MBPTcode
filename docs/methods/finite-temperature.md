# Finite temperature

The imaginary-axis grids of the T = 0 GW routes are keyed on the smallest
transition energy, the HOMO-LUMO gap. For a metal the gap is zero, and a grid
built on it collapses (a tiny gap), divides by zero (a zero gap) or, for a
numerically inverted Fermi level, returns negative frequencies. At a finite
temperature the low-energy cutoff is the temperature. The module
`src/Base/utils/grids/matsubara.py` provides two ways to use that.

## The cheap fix: `thermal_e_min`

`thermal_e_min(beta, gap=0.0, statistics='fermion')` returns the larger of
the gap and the lowest Matsubara frequency, pi/beta for fermions and
2 pi/beta for bosons (`statistics='boson'`), with `beta = 1/kT` in inverse
Hartree. A gapped
molecule at low temperature keeps its gap; a metal gets the temperature. Pass
the result as the e_min of the existing minimax or Gauss-Legendre grids, and
nothing else of the self-energy assembly changes. `beta_from_mf(mf)` reads
`beta` off a smeared mean field (pyscf's `smearing_`), whose width is kT.

```python
from src.Base.utils.grids.matsubara import thermal_e_min

kT = 0.002                                   # Hartree
print(thermal_e_min(1.0 / kT, gap=0.0))      # the e_min of a metal at that kT
```

## The principled fix: the intermediate representation

`IRBasis` is the intermediate-representation basis of Shinaoka, Otsuki,
Ohzeki and Yoshimi (Phys. Rev. B 96, 035147 (2017)) with the sparse sampling
of Li, Wallerberger, Chikano, Yeh, Gull and Shinaoka (Phys. Rev. B 101,
035144 (2020)). It is built from the singular value decomposition of the
analytic-continuation kernel, and depends on temperature and bandwidth only
through the product `Lambda = beta * omega_max`. No gap enters, so nothing
degenerates as it closes; the singular values fall exponentially, and a
metal at Lambda = 10^4 needs a few tens of coefficients. The basis is
constructed on demand and nothing is tabulated. `matsubara_frequencies`,
`ir_sampling` and `ir_continuation_order` give the frequencies, the
sampling points and the order of the greedy-Pade continuation that the
basis size sets.

The fully self-consistent GW of [GW](gw.md#fully-self-consistent-gw-on-finite-temperature-grids)
runs on these grids, and so does the periodic self-energy of metals
(`sigma_c_matsubara_thc`,
[Metals, slabs and molecules on surfaces](periodic-metals-and-slabs.md)).

## Which calculations have a temperature

| calculation | where the temperature comes from | page |
|---|---|---|
| levels, H(k) and excitations of a metal | the Fermi smearing of the mean field, `smearing_(mf, sigma, method='fermi')`; sigma is kT in Hartree | [Metals](periodic-metals-and-slabs.md) |
| the RPA part of the grand potential of a crystal | the same, with `rpa_ecorr_thc(route='time')` | [Crystals](periodic.md#two-factorizations) |
| self-consistent GW of a molecule | `beta` = 1/kT in 1/Hartree | [GW](gw.md#fully-self-consistent-gw-on-finite-temperature-grids) |
| self-consistent GW of a crystal | `Numerics(pbc_scgw=...)` | [Self-consistent GW for crystals](periodic-scgw.md) |
