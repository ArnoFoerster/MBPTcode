# Quick start

```python
from pyscf import gto, scf
from src.SingleReference.ADC import ADCSolver

mol = gto.M(atom='O 0 0 0; H 0 0 0.958; H 0.926 0 -0.240', basis='cc-pVDZ')
mf = scf.RHF(mol).run()

e, Z = ADCSolver(mf, level='adc3').solve()
print(f"ADC(3) IP = {-e[0] * 27.2114:.3f} eV   Z = {Z[0]:.3f}")
```

This is the ionization potential of water. It prints

```text
converged SCF energy = -76.0267929490612
ADC(3) IP = 12.285 eV   Z = 0.935
```

See `examples/` for density fitting, Epstein-Nesbet variants, open-shell
references, several ionization states, and screened singles.

## The pattern of most calculations

1. Build a molecule or a cell with pyscf and converge a mean field.
2. Collect the numerical settings in one `Numerics` object
   (`src.Base.numerics.numerics`). Its sections are dictionaries: `isdf` for the
   interpolation grid, `qp` for the quasiparticles, `bse`, `solvent`, `walk` and so on. A
   setting you leave out takes its default.
3. For energies at one geometry call a function such as `calc_qp_energy` or
   `solve_bse_isdf`. For forces, geometries and vibrations build a **surface** with
   `potential_energy_surface`: an object that knows the energy and the force of one state
   at every geometry.
4. Look at the flags in the result. The code goes on after a numerical difficulty and
   says so ([Warnings, flags and refusals](warnings.md)). An input that makes no sense is
   refused with a message that names it.

An excited state and its force:

```python
from pyscf import gto, scf

from src.Base.declaration import Excitation, GroundState
from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse.surface_factory import potential_energy_surface


def hartree_fock(mol):
    mf = scf.RHF(mol)
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-9
    mf.kernel()
    return mf


mol = gto.M(atom='O 0 0 0; H 0 0 0.958; H 0.926 0 -0.240', basis='cc-pVDZ', verbose=0)
surface = potential_energy_surface(
    mol, hartree_fock,
    ground_state=GroundState('rpa', 'hf'),       # the energy the state sits on
    excitation=Excitation('singlet'),            # its lowest singlet, by BSE@GW
    numerics=Numerics(isdf={'level': 'G1'}))     # the interpolation grid
gradient, energy, info = surface.total_gradient(mol)
print('excitation energy %.3f eV' % (info['omega'] * 27.2114))
print('total energy %.5f Ha, largest force %.4f Ha/Bohr' % (energy, abs(gradient).max()))
```

```text
excitation energy 8.429 eV
total energy -75.94819 Ha, largest force 0.0947 Ha/Bohr
```

## Where to go next

The table [Which feature for which question](index.md#which-feature-for-which-question)
leads from a question to the page and the example that answer it.
