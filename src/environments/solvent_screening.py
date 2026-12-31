"""Solvent-screened Coulomb kernel v -> v + vtilde, vtilde = v chi v.

Duchemin, Jacquemin and Blase, J. Chem. Phys. 144, 164106 (2016),
doi:10.1063/1.4946778, embed a quantum solute (region 1) in a polarizable
continuum (region 2).  Because the two regions have no overlapping orbitals,
P_0 is block diagonal and the Dyson equation for W folds exactly onto
region 1 (their Eqs. (11)-(13)):

    W_11    = v_11^tilde + v_11^tilde P_0,11 W_11
    v^tilde = v_11 + v_12 chi_22 v_21                              (Eq. 12)
    chi_22  = P_0,22 + P_0,22 v_22 chi_22                          (Eq. 13)

chi_22 is the *reducible* (interacting) polarizability of the solvent alone.
So the embedding is one substitution in the interaction,

    v  ->  v + vtilde ,     vtilde = v chi v ,

the second term being the reaction potential (Eq. 15) felt inside the cavity,
and attaching a screening object to an mf makes both chokepoints that hand out
two-electron integrals (dense get_two_electron_integrals_chemist and DF
get_density_fitting_coefficients) return the dressed interaction. How a
method consumes it is the method's: a response kernel (RPA, BSE) screens with
it directly; a GW self-energy is built with the bare interaction and carries
the continuum as Duchemin et al.'s Eq. (18) shift, since screening Sigma with
v + vtilde as well would count the same polarization twice
(`GW.reaction_field`); a route that never forms W (ADC) takes the static
COHSEX operator of `cohsex_correction` instead.

Optical, not static
-------------------
chi must be the solvent response at *optical* frequencies: an added electron
or hole is a fast excitation, so only the solvent's electronic degrees of
freedom follow it (eps_infinity = n^2 ~ 1.78 for water), not its nuclear
reorientation (eps ~ 78.36).  `eps` here therefore defaults to n^2 looked up
from pyscf's SMD solvent table, and a value large enough to be a static
constant is rejected unless `allow_static_eps=True`.

The ground state is the other half of the same recipe, and it is not optional
for either kind of excitation: it relaxes inside PCM(eps_static), because the
solvent nuclei have had time to reorient around a state that is already there.
`mean_field` applies it, so an environment attached to a calculation carries
both constants and a caller cannot take one without the other.  Duchemin,
Guido, Jacquemin and Blase, Chem. Sci. 9, 4430 (2018) split a solvatochromic
shift into a ground-state part, obtained by freezing the polarization
(eps_infinity -> 1) while keeping eps_static, and a response part; for a local
excitation the ground-state part dominates, +0.232 eV of the +0.252 eV that
water puts on acrolein's n->pi*.  It is small for a charged excitation (water
moves its own HOMO by 2.4 meV), which is why an IP is insensitive to it and a
neutral excitation is not.

Equilibrium
-----------
A RELAXED excited state -- a charge-transfer minimum, the state that emits,
either end of an adiabatic gap -- has lived long enough for the solvent nuclei
to reorient around its own density. `equilibrium=True` (or
`equilibrium_partner()`) builds the excitation's whole response at eps_static:
the dressed kernel and the Eq. (18) shift alike, the ground state unchanged in
PCM(eps_static), so E_0 is one function in both modes. In Duchemin et al.'s
reading the Eq. (18) shifts of electron and hole and the dressed direct term
together are the reaction field of the excitation's density difference -- the
state-specific term the slow polarization equilibrates with -- so this is the
neutral counterpart of a charged state's equilibrium level, Eq18(eps_static)
in place of Eq18(eps_inf). The dressed EXCHANGE term, the reaction field of the
transition density, moves to eps_static with it: the equilibrium convention of
linear-response PCM excited-state optimizations (Scalmani, Frisch, Mennucci,
Tomasi, Cammi and Barone, J. Chem. Phys. 124, 094107 (2006)). That term
vanishes for a triplet and is small for a charge-transfer singlet; for a
bright local singlet it overstates the equilibrium shift by its own
(f(eps_static) - f(eps_inf)) share. That makes this the 'full' mode; the
default of `environment.equilibrium_environment` is the 'split' one, which
keeps the exchange optical (`split_equilibrium`). eps_static = eps_inf
reproduces the non-equilibrium object exactly. A vertical EMISSION from the
relaxed state would want the ground state in the excited state's slow field,
which no mode builds.

Discretization
--------------
vtilde is evaluated with pyscf's PCM apparent-surface-charge machinery: a
source charge distribution produces the potential v_k on cavity surface point
k, the surface responds with charges q = K^-1 R v, and the reaction potential
that those charges generate back inside the cavity is the second term of
Eq. (12).  With the symmetrized response Q = (K^-1 R + (K^-1 R)^T)/2 that
pyscf itself uses,

    vtilde(rho_1, rho_2) = sum_kk' v_k[rho_1] Q_kk' v_k'[rho_2] ,

which is negative semi-definite (screening lowers the interaction) and only
needs the one-electron grid potentials v_k, never a four-index object.

Limitations
-----------
  * One-way coupling. The continuum responds to the solute; the solute's own
    electrons do not respond back to the induced solvent density beyond linear
    response in the dressed W. Explicit-solvent GW (Weng and Vlcek, J. Chem.
    Phys. 155, 054104 (2021)) finds the indirect solvent-to-solute back-action
    carries up to 68 % of the quasiparticle shift of small molecules in water;
    a continuum reaction field has no representation of it.
  * Post-SCF. The optical response is added after the SCF: the orbitals and
    orbital energies are those of the ground state in PCM(eps_static) and are
    not relaxed in the optical field.
  * Vertical, non-equilibrium charged states by default. The slow
    (orientational) polarization belongs to the N-electron ground state; the
    ion's equilibrium relaxation is the opt-in `equilibrium=True`
    (`reaction_field.equilibrium_level_shift`, on `static_partner`), a
    classical correction after the quasiparticle equation.
  * No solvent number density or molecular size: two solvents with the same
    eps and cavity are one solvent here.
  * Outlying charge. A diffuse basis or an anion puts density outside the
    cavity, which the apparent-surface-charge model treats only approximately
    (SS(V)PE and IEF-PCM correct for it; C-PCM does not).
  * Unrestricted references take Eq. (18) on every GW route (Casida,
    imaginary frequency, space-time and its contour continuations, and qsGW
    through its continuum operator): one W from both spins and each spin
    orbital's own shift. Their nuclear gradients and the BSE remain
    restricted-only.
"""

import numpy as np
import scipy.linalg

from pyscf import df as pyscf_df
from pyscf import gto
from pyscf import solvent as pyscf_solvent
from pyscf.data import radii as pyscf_radii
from pyscf.solvent import pcm as pyscf_pcm
from pyscf.solvent.smd import solvent_db

from src.Base.basis.ri_fallback import auxbasis_for, element_basis_name, pure_element
from src.Base.geometry.geometry import elements_of
from src.Base.numerics.numerics import required_numerics
from src.Base.numerics.constants import (BOHR_TO_ANGSTROM, HARTREE_TO_EV, ISDF_TILE_GB,
                                         COSMO_RADII_ANGSTROM, PCM_LEBEDEV_ORDER,
                                         SOLVENT_PLASMON_EV,
                                         SOLVENT_RI_PROBE_ORBITALS,
                                         SOLVENT_RI_RESIDUAL_MAX)
from src.Base.factorization.distributed_df import distributed_mean_field, scf_prelude
from src.Base.environment_seam import attach_environment
from src.Base.utils.parallel.memory import fits
from src.environments.pcm_derivatives import (bound_pyscf_pcm_blocks, by_atom,
                                              cavity_blocks,
                                              solver_bilinear_gradient)
from src.environments.pcm_factorization import factorize_once
from src.Base.pyscf.pyscf_interface import auxmol_of, require_closed_shell_or_unrestricted
from src.Base.factorization.separable_ri import auxmol_key
from src.Base.utils.parallel.threads import blas_single_threaded

# n^2 below this is not a plausible optical dielectric constant for a
# condensed phase; above it the caller almost certainly passed a static eps by
# mistake (water: 1.78 optical vs 78.36 static).
_MAX_PLAUSIBLE_OPTICAL_EPS = 10.0
# I + M (the screened Coulomb metric in the whitened auxiliary basis) must stay
# positive definite: v + vtilde is still a positive kernel, so an eigenvalue at
# or below this floor means the PCM discretization has over-screened.
_MIN_SCREENED_METRIC_EIGENVALUE = 1e-6


def solvent_dielectrics(name):
    """(eps_optical, eps_static) for a named solvent, from pyscf's SMD table.

    eps_optical = n^2 with n the refractive index -- the constant that screens
    a fast (photoemission/optical) excitation, and the one this module wants.
    eps_static additionally contains the nuclear reorientation of the solvent
    and belongs in the *ground-state* SCF, not here.
    """
    key = name.lower()
    if key not in solvent_db:
        raise KeyError(
            f"unknown solvent {name!r}; pyscf's SMD table has "
            f"{len(solvent_db)} entries, e.g. 'water', 'acetonitrile', "
            f"'toluene' -- or pass eps= explicitly")
    descriptors = solvent_db[key]
    return descriptors[0] ** 2, descriptors[5]


def resolve_optical_eps(eps=None, solvent=None, allow_static_eps=False):
    """(eps_optical, eps_static_or_None) from either an explicit eps or a
    solvent name, with the optical-vs-static guard.

    Split out from SolventScreening so every caller rejects a static constant
    the same way.
    """
    if (eps is None) == (solvent is None):
        raise ValueError("pass exactly one of eps= or solvent=")
    if solvent is not None:
        eps, eps_static = solvent_dielectrics(solvent)
    else:
        eps_static = None
    if eps < 1.0:
        raise ValueError(f"eps = {eps} < 1 is not a dielectric constant")
    if eps > _MAX_PLAUSIBLE_OPTICAL_EPS and not allow_static_eps:
        raise ValueError(
            f"eps = {eps} looks like a *static* dielectric constant. The "
            f"screening of an added electron or hole is optical: use "
            f"eps = n^2 (water 1.78, not 78.36) -- solvent_dielectrics() "
            f"returns both. Pass allow_static_eps=True to force it (that "
            f"is the equilibrium limit, correct only for a process slow "
            f"enough for the solvent nuclei to relax).")
    return eps, eps_static


def dynamic_screening_factor(omega, omega_p):
    """g(iw) = Omega_p^2 / (w^2 + Omega_p^2), omega and omega_p in Hartree.

    The fraction of the solvent's static electronic response that survives at
    imaginary frequency w: 1 below the solvent's pole, falling as Omega_p^2/w^2
    above it, so the solvent goes transparent where it has no oscillator
    strength. Omega_p -> infinity is the adiabatic limit g == 1.
    """
    return omega_p ** 2 / (np.asarray(omega, float) ** 2 + omega_p ** 2)


def solvent_plasmon_energy(solvent, rule='f_sum'):
    """Omega_p in Hartree for a named solvent, from `SOLVENT_PLASMON_EV`.

    rule: 'f_sum' for the value that matches the model's high-frequency tail to
    the f-sum rule, 'fit' for the fit to the measured visible-UV response.
    """
    key = None if solvent is None else solvent.lower()
    if key not in SOLVENT_PLASMON_EV:
        raise KeyError(
            f"no single-pole energy tabulated for solvent {solvent!r}; "
            f"SOLVENT_PLASMON_EV has {sorted(SOLVENT_PLASMON_EV)} -- add it "
            f"there or pass omega_p= explicitly (in Hartree)")
    value = SOLVENT_PLASMON_EV[key].get(rule)
    if value is None:
        raise KeyError(
            f"solvent {solvent!r} has no {rule!r} single-pole energy; the "
            f"literature fit exists for water only, and the f-sum-rule value "
            f"follows from the solvent's own electron density")
    return value / HARTREE_TO_EV


# The named radius sets a cavity's spheres are drawn from, each scaled by
# vdw_scale: pyscf's modified Bondi set (Bondi's radii with hydrogen at 1.1
# Angstrom, its PCM default), the UFF radii of Rappe et al. (half the UFF
# bond distances x_i, Gaussian's default set) and the COSMO-optimized radii of
# Klamt et al. (`COSMO_RADII_ANGSTROM`).
RADII_SETS = ('bondi', 'uff', 'cosmo')


def _radius_table(name):
    """The unscaled radius of every element of the radius set `name`, in Bohr,
    indexed by nuclear charge (NaN where the set has none)."""
    if name == 'bondi':
        return np.asarray(pyscf_pcm.modified_Bondi, float)
    if name == 'uff':
        return np.asarray(pyscf_radii.UFF, float)
    if name == 'cosmo':
        table = np.full(len(pyscf_pcm.modified_Bondi), np.nan)
        for symbol, r in COSMO_RADII_ANGSTROM.items():
            table[gto.charge(symbol)] = r / BOHR_TO_ANGSTROM
        return table
    raise ValueError(f'radius set {name!r}: one of {RADII_SETS}')


def cavity_radii(cavity):
    """The sphere radius of every element in Bohr (indexed by nuclear charge)
    of a cavity's settings: its own radii_table when one was given, else the
    named set times vdw_scale plus the probe radius, the rule pyscf applies to
    its modified Bondi set."""
    if cavity.get('radii_table') is not None:
        return np.asarray(cavity['radii_table'], float)
    return (cavity['vdw_scale'] * _radius_table(cavity.get('radius_set', 'bondi'))
            + cavity['r_probe'] / BOHR_TO_ANGSTROM)


def pcm_radii_table(cavity):
    """What a pyscf PCM's `radii_table` is set to for these settings: None for
    the modified Bondi set without a table of its own (pyscf builds exactly
    `cavity_radii` from vdw_scale and r_probe), else `cavity_radii`."""
    if cavity.get('radii_table') is None and cavity.get('radius_set', 'bondi') == 'bondi':
        return None
    return cavity_radii(cavity)


def require_radii(cavity, elements):
    """Refuse a cavity whose radius set has no radius for one of `elements`."""
    table = cavity_radii(cavity)
    missing = sorted({e for e in elements if not np.isfinite(table[gto.charge(e)])})
    if missing:
        raise ValueError(
            f"the {cavity.get('radius_set', 'bondi')!r} radius set has no radius for "
            f"{', '.join(missing)}: name another set for this molecule")


def normalize_cavity_atoms(cavity_atoms, unit='Angstrom'):
    """((symbol, (3,) Bohr), ...) of the spheres a cavity adds, or None."""
    if cavity_atoms is None:
        return None
    scale = 1.0 if str(unit).lower() == 'bohr' else 1.0 / BOHR_TO_ANGSTROM
    out = tuple((str(symbol), np.asarray(xyz, float).reshape(3) * scale)
                for symbol, xyz in cavity_atoms)
    return out or None


class CavitySpheres:
    """The sphere set of a cavity: the solute's atoms, then the shell's.

    What pyscf's `gen_surface` and `PCM.build` read of a molecule -- the
    centres, the element of each for its radius (`atom_symbol` up to pyscf
    2.12, `elements` from 2.13), and the integral suffix -- and nothing else:
    no basis functions, no electrons.
    """

    def __init__(self, mol, cavity_atoms):
        self._symbols = ([mol.atom_symbol(i) for i in range(mol.natm)]
                         + [symbol for symbol, _ in cavity_atoms])
        self._coords = np.vstack([mol.atom_coords(unit='B')]
                                 + [np.reshape(xyz, (1, 3))
                                    for _, xyz in cavity_atoms])
        self.natm = len(self._symbols)
        self.cart = mol.cart

    def atom_symbol(self, ia):
        return self._symbols[ia]

    @property
    def elements(self):
        """The element of every sphere (pyscf's `Mole.elements`, which its
        PCM reads for the radii from 2.13 on)."""
        return [gto.mole._std_symbol(s) for s in self._symbols]

    def atom_coords(self, unit='Bohr'):
        if str(unit).upper() not in ('B', 'BOHR', 'AU'):
            return self._coords * BOHR_TO_ANGSTROM
        return self._coords.copy()

    def atom_charges(self):
        return np.array([gto.charge(s) for s in self._symbols], dtype=int)

    def _add_suffix(self, intor):
        return intor + ('_cart' if self.cart else '_sph')


class EnclosingPCM(pyscf_pcm.PCM):
    """pyscf's PCM on a cavity that encloses the solute and a fixed explicit shell.

    The surface is generated from the spheres of both (`CavitySpheres`);
    everything the solute contributes (its nuclear potential on the surface,
    its electronic potential, the potential matrix) still comes from `mol`,
    the solute alone. The shell is cavity and nothing else: it carries no
    nuclear charge and no basis functions here, and its own response is the
    business of whatever polarizable sites stand at its atoms
    (`composite_environment.ContinuumWithSites`).

    The shell does not ride the solute's atoms, and pyscf's surface gradient
    assigns every grid point to a solute atom, so a force on this cavity is not
    built (`SolventScreening.differentiable` is False with a shell).
    """

    _keys = pyscf_pcm.PCM._keys.union({'cavity_atoms'})

    def __init__(self, mol, cavity_atoms):
        super().__init__(mol)
        self.cavity_atoms = cavity_atoms

    def build(self, ng=None):
        solute = self.mol
        self.mol = CavitySpheres(solute, self.cavity_atoms)
        try:
            super().build(ng)
        finally:
            self.mol = solute
        # the nuclear potential on the surface is the solute's alone
        grid = self.surface['grid_coords']
        fakemol = gto.fakemol_for_charges(grid,
                                          expnt=self.surface['charge_exp'] ** 2)
        nuclei = gto.fakemol_for_charges(solute.atom_coords(unit='B'))
        v_ng = gto.mole.intor_cross(solute._add_suffix('int2c2e'), nuclei,
                                    fakemol)
        self.v_grids_n = np.dot(solute.atom_charges(), v_ng)
        return self


class SolventScreening:
    """The reaction-field kernel vtilde = v chi v of a PCM continuum.

    Hands out vtilde in whichever representation a consumer needs:
      * `kernel_mo`      -- dense (pq|rs) chemist-order correction, for the
                            four-index route;
      * `whitened_transform` -- the (naux, naux) matrix T with
                            B -> T B turning a Coulomb-metric RI factor into
                            one that reproduces (pq|v + vtilde|rs), for the DF
                            route;
      * `aux_kernel`     -- vtilde_PQ itself, which dresses the metric of a
                            separable factorization.

    All come from the same surface response, so the routes agree to the RI
    error of the underlying B (tests/test_solvent_screening.py pins this). The
    class satisfies `src.Base.environment_seam.Environment`: `for_geometry` rebuilds
    the cavity around displaced atoms and `static_self_energy` is the static
    COHSEX operator of `cohsex_correction`.
    """

    def __init__(self, mol, eps=None, solvent=None, method='IEF-PCM',
                 lebedev_order=PCM_LEBEDEV_ORDER, vdw_scale=1.2, r_probe=0.0,
                 radii_table=None, radius_set='bondi', allow_static_eps=False,
                 eps_static=None,
                 omega_p=None, cavity_atoms=None, cavity_unit='Angstrom',
                 equilibrium=False, frozen_polarization=False):
        """eps: optical dielectric constant. Give this or `solvent` (a name in
        pyscf's SMD table, whose refractive index sets eps = n^2), not both.
        method/lebedev_order/vdw_scale/r_probe/radii_table are handed straight
        to pyscf's PCM and carry its meanings and defaults, lebedev_order
        aside (`PCM_LEBEDEV_ORDER`, 50 points per sphere against the 302 of
        pyscf's order 29).

        radius_set: the named radius set (`RADII_SETS`) that vdw_scale multiplies,
        pyscf's modified Bondi set by default; a radii_table of one's own
        replaces it and is given with the default name only. A medium names
        the set and the scale together as one cavity convention
        (`src.environments.medium`).

        eps_static: the constant the ground state relaxes in, which `mean_field`
        puts the SCF inside. A solvent name supplies it; an explicit optical eps
        needs it explicitly.

        frozen_polarization: declares the frozen-polarization limit, a bare
        ground state with only the optical response modelled, rather than a
        solvated calculation; it takes an explicit eps and no eps_static.
        Without eps_static and without this declaration `mean_field` refuses.

        equilibrium: the excitation's response at eps_static as well (see
        Equilibrium in the module docstring): a relaxed excited state, its
        minimum and the adiabatic gap. `eps` stays the optical constant and is
        kept as `eps_optical`; `self.eps` is the constant the response is
        built at. Needs eps_static.

        omega_p: the solvent's single-pole energy in Hartree, which sets how
        fast its reaction field dies with imaginary frequency through
        `dynamic_factor`. A named solvent takes the f-sum-rule value from
        `SOLVENT_PLASMON_EV`; an explicit `eps` with no name has no spectrum to
        take one from and stays adiabatic (g == 1) unless given one. It is a
        property of the solvent, so it travels with eps and eps_static rather
        than being set per calculation.

        cavity_atoms: ((symbol, xyz), ...) of an explicit shell the cavity
        encloses together with the solute, in `cavity_unit`; fixed in space,
        so every geometry's cavity is rebuilt around the solute's atoms and
        these. The ground state's PCM (`mean_field`) and the optical response
        share that one cavity. The shell adds no charge; pair it with
        polarizable sites at its atoms (`ContinuumWithSites`) for it to
        respond.

        The static one-body term is not optional. A continuum acts through two
        channels, the reaction field of the transition density (reaching a
        response kernel through the dressed metric) and the reaction field of
        the density difference (shifting the one-body energies), and neither
        is meaningful alone: the first misses charge transfer, the second a
        bright local excitation. So there is no switch.
        """
        if hasattr(mol, 'lattice_vectors'):
            raise NotImplementedError(
                "PCM screening is molecular only -- a periodic Cell has no "
                "cavity to carve.")
        eps, named_static = resolve_optical_eps(eps, solvent, allow_static_eps)
        if eps_static is None:
            eps_static = named_static
        elif eps_static < eps:
            raise ValueError(
                f"eps_static = {eps_static} below the optical eps = {eps}: the "
                f"static constant contains the solvent's nuclear reorientation "
                f"on top of its electronic response and cannot be the smaller.")
        self.frozen_polarization = bool(frozen_polarization)
        if self.frozen_polarization and eps_static is not None:
            raise ValueError(
                f'frozen_polarization keeps the ground state bare, and this '
                f'continuum has eps_static = {eps_static} to relax it in (a '
                f'named solvent supplies one): declare one or the other')
        self.equilibrium = bool(equilibrium)
        self.eps_optical = eps
        if self.equilibrium:
            if eps_static is None:
                raise ValueError(
                    'equilibrium solvation puts the response at eps_static, '
                    'and none was given: pass eps_static or a solvent name')
            eps = eps_static

        self.mol = mol
        self.eps = eps
        self.eps_static = eps_static
        self.solvent = solvent
        self.method = method
        if omega_p is None and solvent is not None:
            omega_p = solvent_plasmon_energy(solvent)
        self.omega_p = None if omega_p is None else float(omega_p)
        self.cavity_atoms = normalize_cavity_atoms(cavity_atoms, cavity_unit)
        # a shell's spheres do not ride the atoms; see EnclosingPCM
        self.differentiable = self.cavity_atoms is None
        if radius_set not in RADII_SETS:
            raise ValueError(f'radius_set={radius_set!r}: one of {RADII_SETS}')
        if radii_table is not None and radius_set != 'bondi':
            raise ValueError(f'radius_set={radius_set!r} names a radius set and a '
                             f'radii_table was given as well: pass one')
        self._cavity = dict(lebedev_order=lebedev_order, vdw_scale=vdw_scale,
                            r_probe=r_probe, radii_table=radii_table, radius_set=radius_set,
                            cavity_atoms=self.cavity_atoms,
                            cavity_unit='Bohr')

        self._pcm = self.new_pcm(mol)
        self._pcm.eps = eps
        self._pcm.method = method
        self._pcm.lebedev_order = lebedev_order
        self._pcm.vdw_scale = vdw_scale
        self._pcm.r_probe = r_probe
        require_radii(self._cavity, CavitySpheres(mol, self.cavity_atoms or ()).elements)
        self._pcm.radii_table = pcm_radii_table(self._cavity)
        self._pcm.verbose = 0
        bound_pyscf_pcm_blocks(self._pcm)
        self._pcm.build()
        factorize_once(self._pcm)

        self._response = None
        self._v_ao = None
        self._aux_cache = {}
        self._transform_cache = {}

    @property
    def cavity_settings(self):
        """{lebedev_order, vdw_scale, r_probe, radii_table, radii,
        cavity_atoms, cavity_unit}: the cavity every PCM of this continuum is
        built on, a copy."""
        return dict(self._cavity)

    def new_pcm(self, mol):
        """pyscf's PCM around `mol`, enclosing the shell when there is one."""
        if self.cavity_atoms is None:
            return pyscf_pcm.PCM(mol)
        return EnclosingPCM(mol, self.cavity_atoms)

    def cavity_spheres(self):
        """(centres (n, 3) Bohr, radii (n,) Bohr) of every sphere of the cavity:
        the solute's atoms, then the shell's, on this object's radius rule."""
        centres = [self.mol.atom_coord(i) for i in range(self.mol.natm)]
        charges = list(self.mol.atom_charges())
        for symbol, xyz in (self.cavity_atoms or ()):
            centres.append(xyz)
            charges.append(gto.charge(symbol))
        return np.array(centres), cavity_radii(self._cavity)[charges]

    # ---- surface response -------------------------------------------------

    @property
    def ngrids(self):
        return self._pcm.surface['grid_coords'].shape[0]

    def response_matrix(self):
        """Symmetrized apparent-surface-charge response Q: q = Q v.

        pyscf solves q = K^-1 R v and symmetrizes as (q + R^T K^-T v)/2; the
        same symmetrization here makes vtilde exactly symmetric under
        (pq) <-> (rs), which the four-index and DF consumers both require.
        Negative semi-definite: a positive test charge induces negative
        surface charge, so the reaction potential screens.
        """
        if self._response is None:
            self._response = symmetrized_response(self._pcm)
        return self._response

    def _fakemol(self, grids=None):
        """Gaussian-smeared surface point charges: the same regularized
        charges pyscf's PCM uses in _get_v/_get_vmat, so our grid potentials
        and its K/R matrices refer to one and the same discretization.

        `grids` restricts it to a slice of the surface: each grid point is one
        s-function, so slicing the points slices the third index of every
        potential below.
        """
        surface = self._pcm.surface
        crd, expnt = surface['grid_coords'], surface['charge_exp']
        if grids is not None:
            crd, expnt = crd[grids], expnt[grids]
        return gto.fakemol_for_charges(crd, expnt=expnt ** 2)

    # ---- grid potentials of the source distributions ----------------------

    def grid_blocks(self, nbasis, live=3, budget_gb=ISDF_TILE_GB):
        """Slices of the surface grid whose (nbasis, nbasis, nk) potentials fit.

        The grid potential is the one object in this module that scales as
        nao^2 ngrids (~10 GB at 100 atoms in a double-zeta basis), and the
        COHSEX correction wants three of them at once. `live` is how many are
        held per block.
        """
        per = 8.0 * nbasis * nbasis * max(live, 1)
        nk = fits(budget_gb, per)
        return [(k0, min(k0 + nk, self.ngrids))
                for k0 in range(0, self.ngrids, nk)]

    def ao_grid_potential(self, mol, grids=None):
        """v_k[phi_mu phi_nu], shape (nao, nao, ngrids).

        The whole grid is cached: this is the one expensive integral in the
        module. `grids` asks for one slice of it instead, for a streamed
        consumer: a slice of the cache when the whole array exists, and
        otherwise the integrals of that slice alone.
        """
        if grids is not None:
            if self._v_ao is not None:
                return self._v_ao[:, :, grids]
            self._check_mol(mol)
            return pyscf_df.incore.aux_e2(mol, self._fakemol(grids),
                                          intor='int3c2e', aosym='s1')
        if self._v_ao is None:
            self._check_mol(mol)
            self._v_ao = pyscf_df.incore.aux_e2(
                mol, self._fakemol(), intor='int3c2e', aosym='s1')
        return self._v_ao

    def mo_grid_potential(self, mol, mo_coeff, budget_gb=ISDF_TILE_GB):
        """v_k[phi_p phi_q], shape (nmo, nmo, ngrids).

        Transformed grid block by grid block, so the AO potential (the same
        size) never has to exist beside the answer.
        """
        mo_coeff = np.asarray(mo_coeff, float)
        nmo = mo_coeff.shape[1]
        out = np.empty((nmo, nmo, self.ngrids))
        for k0, k1 in self.grid_blocks(max(nmo, mo_coeff.shape[0]),
                                       budget_gb=budget_gb):
            v_ao = self.ao_grid_potential(mol, grids=slice(k0, k1))
            half = np.tensordot(mo_coeff, v_ao, axes=(0, 0))    # (p, nu, k)
            out[:, :, k0:k1] = np.tensordot(mo_coeff, half,
                                            axes=(0, 1)).transpose(1, 0, 2)
        return out

    def ov_grid_potential(self, mol, mo_occ, mo_vir, budget_gb=ISDF_TILE_GB):
        """v_k[phi_i phi_a], shape (nocc, nvir, ngrids): the surface potential
        of the occupied-virtual pair densities alone, which is all a
        transition density needs (mo_grid_potential holds every pair).
        Transformed grid block by grid block like mo_grid_potential."""
        mo_occ = np.asarray(mo_occ, float)
        mo_vir = np.asarray(mo_vir, float)
        no, nv = mo_occ.shape[1], mo_vir.shape[1]
        out = np.empty((no, nv, self.ngrids))
        for k0, k1 in self.grid_blocks(mo_occ.shape[0], live=2,
                                       budget_gb=budget_gb):
            v_ao = self.ao_grid_potential(mol, grids=slice(k0, k1))
            half = np.tensordot(mo_occ, v_ao, axes=(0, 0))      # (i, nu, k)
            out[:, :, k0:k1] = np.tensordot(half, mo_vir, axes=(1, 0)
                                            ).transpose(0, 2, 1)
        return out

    def density_grid_potential(self, mol, density, budget_gb=ISDF_TILE_GB):
        """v_k[rho] = sum_mn rho_mn v_k[phi_m phi_n] of an AO density on the
        surface grid, shape (ngrids,), streamed over grid blocks."""
        density = np.asarray(density, float)
        out = np.empty(self.ngrids)
        for k0, k1 in self.grid_blocks(density.shape[0], live=1,
                                       budget_gb=budget_gb):
            v_ao = self.ao_grid_potential(mol, grids=slice(k0, k1))
            out[k0:k1] = np.tensordot(density, v_ao, axes=((0, 1), (0, 1)))
        return out

    def state_specific_energy(self, mol, density, budget_gb=ISDF_TILE_GB):
        """(E_SS, dV): the classical reaction-field energy of a density
        difference in this continuum, E_SS = 1/2 dV^T Q dV in Hartree, with dV
        its potential on the surface grid and Q the response matrix
        (`response_matrix`, q = Q v), so the energy is <= 0.

        It is the polarization energy of the charge drho alone: the response
        of the solvent to the change of the solute's density, which a
        state-specific solvation model adds to an excitation energy computed
        without it. The electron charge's sign squares out. One continuum,
        one dielectric constant: the optical object gives the vertical value,
        its `static_partner` the equilibrium one.
        """
        dv = self.density_grid_potential(mol, density, budget_gb=budget_gb)
        return 0.5 * float(dv @ self.response_matrix() @ dv), dv

    def aux_grid_potential(self, auxmol):
        """v_k[chi_P] for auxiliary basis functions, shape (naux, ngrids): the
        paper's ingredient for its Eq. (16) vtilde_{beta beta'}."""
        return gto.mole.intor_cross('int2c2e', auxmol, self._fakemol())

    # ---- vtilde in the two representations consumers need -----------------

    def kernel_mo(self, mol, mo_bra, mo_ket=None):
        """vtilde as a dense chemist-order (pq|rs) correction.

        Rows (pq) are built from `mo_bra`, columns (rs) from `mo_ket` (default:
        the same), so the UHF aa / ab / bb blocks each get their own call.
        """
        v_bra = self.mo_grid_potential(mol, mo_bra)
        v_ket = (v_bra if mo_ket is None or mo_ket is mo_bra
                 else self.mo_grid_potential(mol, mo_ket))
        n_bra, n_ket, ng = v_bra.shape[0], v_ket.shape[0], self.ngrids
        screened = v_bra.reshape(-1, ng) @ self.response_matrix()
        return (screened @ v_ket.reshape(-1, ng).T).reshape(
            n_bra, n_bra, n_ket, n_ket)

    def kernel_ao(self, mol):
        """vtilde as a dense chemist-order (mu nu|lambda sigma) correction."""
        v_ao = self.ao_grid_potential(mol)
        nao, ng = v_ao.shape[0], self.ngrids
        screened = v_ao.reshape(-1, ng) @ self.response_matrix()
        return (screened @ v_ao.reshape(-1, ng).T).reshape(nao, nao, nao, nao)

    def cohsex_correction(self, mol, mo_coeff, nocc,
                          budget_gb=ISDF_TILE_GB):
        """Static COHSEX self-energy of the reaction field, (nmo, nmo) in the MO
        basis of `mo_coeff`: the *first order in vtilde* term that the
        v -> v + vtilde substitution cannot generate by itself.

        Every correlated method here is built on a mean field whose exchange
        operator is the bare Sigma_x = -sum_occ v: the ADC
        secular matrix starts at Sigma^(2), and the GW quasiparticle equation
        adds only Sigma_c on top of eps_HF.  Substituting v -> v + vtilde
        therefore reaches those methods only at order vtilde*v and beyond: the
        leading reaction-field term drops out, and with it nearly all of
        the polarization energy.  What is missing is the paper's
        static COHSEX operator (its Eqs. (20)-(22)) evaluated with vtilde in
        place of (W - v):

            Sigma^SEX_pq = - sum_i^occ  (p i|vtilde|i q)
            Sigma^COH_pq = 1/2 sum_n^all (p n|vtilde|n q)     [sum_n |n><n| ~ delta]

        so that, writing the two together,

            Sigma^solv = 1/2 ( sum_a^virt - sum_i^occ ) (p .|vtilde|. q) .

        The sign structure is the classical image-charge result: with vtilde
        locally constant at -lambda the diagonal is +lambda/2 for an occupied
        level and -lambda/2 for a virtual one, i.e. the Born stabilization
        -q^2/2a (1 - 1/eps) of both the cation and the anion.  The IP drops and
        the EA rises by the same amount; the gap closes.

        Add it to the static (one-body, frequency-independent) part of whatever
        self-energy is being solved (Sigma(infinity) for ADC,
        `xc_correction` for the GW quasiparticle equation).  It is first order
        in vtilde and zeroth order in v, so it does not double count anything
        the substituted interaction produces (those terms all carry at least
        one bare v).

        nocc: occupied orbital count *in this spin channel* (for a closed-shell
        restricted reference, the doubly-occupied count: exchange is
        same-spin, so there is no factor of two).

        The response matrix couples every grid point to every other, so the MO
        potential is held whole; what is streamed is the potential it is built
        from and the responded copy, which is the difference between three
        (nmo, nmo, ngrids) arrays at once and one plus a block.
        """
        v_mo = self.mo_grid_potential(mol, mo_coeff, budget_gb=budget_gb)
        nmo = v_mo.shape[0]
        if not 0 <= nocc <= nmo:
            raise ValueError(f"nocc={nocc} outside [0, {nmo}]")
        Q = self.response_matrix()
        virt = np.zeros((nmo, nmo))
        occ = np.zeros((nmo, nmo))
        for k0, k1 in self.grid_blocks(nmo, live=1, budget_gb=budget_gb):
            responded = np.tensordot(v_mo, Q[k0:k1], axes=(2, 1))
            virt += np.einsum('pak,aqk->pq', responded[:, nocc:],
                              v_mo[nocc:, :, k0:k1], optimize=True)
            occ += np.einsum('pik,iqk->pq', responded[:, :nocc],
                             v_mo[:nocc, :, k0:k1], optimize=True)
        return 0.5 * (virt - occ)

    def aux_kernel(self, auxmol):
        """vtilde_{PQ} between auxiliary functions, the paper's Eq. (16)."""
        key = auxmol_key(auxmol)
        if key not in self._aux_cache:
            v_aux = self.aux_grid_potential(auxmol)
            self._aux_cache[key] = v_aux @ self.response_matrix() @ v_aux.T
        return self._aux_cache[key]

    def fit_residual(self, mol, auxmol, mo_occ, mo_vir,
                     budget_gb=ISDF_TILE_GB):
        """Relative error of `aux_kernel`'s representation of vtilde on the
        pair densities phi_i phi_a of `mo_occ` x `mo_vir`.

        Every route reads vtilde as c_ia^T vtilde_PQ c_jb with c = J^-1 (P|ia)
        the Coulomb fit of the pair density, and vtilde_PQ = v_k[chi_P] Q_kl
        v_l[chi_Q] is exact for the FITTED density. What is not exact is the
        fitted density's potential on the cavity, which lies in the solute's
        tail where an auxiliary set without diffuse functions has nothing. So
        the residual is

            || G_fit - G || / || G ||,   G[ia, k] = v_k[phi_i phi_a],
                                         G_fit = (P|ia)^T J^-1 v_k[chi_P]

        and vtilde's own error is first order in it. The integrals are streamed:
        the AO potential by grid block, the three-centre ones by auxiliary
        shell block, so nothing of size nao^2 x ngrids or nao^2 x naux is held.
        """
        mo_occ = np.asarray(mo_occ, float)
        mo_vir = np.asarray(mo_vir, float)
        npair = mo_occ.shape[1] * mo_vir.shape[1]
        exact = np.empty((npair, self.ngrids))
        for k0, k1 in self.grid_blocks(mol.nao_nr(), budget_gb=budget_gb):
            v_ao = self.ao_grid_potential(mol, grids=slice(k0, k1))
            half = np.tensordot(mo_occ, v_ao, axes=(0, 0))     # (i, nu, k)
            exact[:, k0:k1] = np.tensordot(half, mo_vir, axes=(1, 0)) \
                .transpose(0, 2, 1).reshape(npair, k1 - k0)
        pair = np.empty((npair, auxmol.nao_nr()))
        ao_loc = auxmol.ao_loc_nr()
        per = 8.0 * mol.nao_nr() ** 2
        step = max(1, fits(budget_gb, per, least=0)
                   * auxmol.nbas // max(auxmol.nao_nr(), 1))
        for s0 in range(0, auxmol.nbas, step):
            s1 = min(s0 + step, auxmol.nbas)
            block = pyscf_df.incore.aux_e2(
                mol, auxmol, intor='int3c2e', aosym='s1',
                shls_slice=(0, mol.nbas, 0, mol.nbas, s0, s1))
            half = np.tensordot(mo_occ, block, axes=(0, 0))    # (i, nu, P)
            pair[:, ao_loc[s0]:ao_loc[s1]] = np.tensordot(
                half, mo_vir, axes=(1, 0)).transpose(0, 2, 1).reshape(
                    npair, ao_loc[s1] - ao_loc[s0])
        metric = scipy.linalg.cho_factor(auxmol.intor('int2c2e'))
        fitted = pair @ scipy.linalg.cho_solve(metric,
                                               self.aux_grid_potential(auxmol))
        return float(np.linalg.norm(fitted - exact) / np.linalg.norm(exact))

    def require_fit(self, mol, auxmol, mo_coeff, nocc):
        """`fit_residual` on the SOLVENT_RI_PROBE_ORBITALS frontier orbitals
        each side of the gap, refused above SOLVENT_RI_RESIDUAL_MAX.

        An auxiliary set other than the orbital basis's own `<basis>-ri`, where
        pyscf has one, is refused before anything is integrated: cc-pvdz-ri
        under aug-cc-pVDZ misses the diffuse tail the cavity sees and moves S1,
        T1 and dEST by 20-44 meV.
        """
        basis, aux = mol.basis, auxmol.basis
        if isinstance(basis, str) and isinstance(aux, str):
            try:
                partner = auxbasis_for(basis, [mol.atom_pure_symbol(i)
                                               for i in range(mol.natm)])
            except ValueError:
                partner = None
            if partner is not None and aux.lower() != partner:
                raise ValueError(
                    f'the reaction field is represented in {aux}, not in '
                    f'{partner}, the auxiliary partner of {basis}: a set '
                    f'without the basis\'s diffuse functions cannot carry its '
                    f'pair densities\' potential on the cavity')
        elif isinstance(basis, dict):
            # a per-element or per-atom basis: each key's set against its
            # own partner
            for el in elements_of(mol):
                mine = element_basis_name(basis, el)
                have = element_basis_name(aux, el) if isinstance(aux, (dict, str)) \
                    else None
                try:
                    partner = auxbasis_for(mine, [pure_element(el)])
                except ValueError:
                    partner = None
                if partner is not None and have != partner:
                    raise ValueError(
                        f'the reaction field is represented in {have} on {el}, '
                        f'not in {partner}, the auxiliary partner of {mine}: a '
                        f'set without the basis\'s diffuse functions cannot '
                        f'carry its pair densities\' potential on the cavity')
        mo_coeff = np.asarray(mo_coeff, float)
        n = SOLVENT_RI_PROBE_ORBITALS
        residual = self.fit_residual(mol, auxmol,
                                     mo_coeff[:, max(0, nocc - n):nocc],
                                     mo_coeff[:, nocc:nocc + n])
        if residual > SOLVENT_RI_RESIDUAL_MAX:
            raise ValueError(
                f'{aux} represents the reaction field of the frontier pair '
                f'densities with a relative error of {residual:.3f} on the '
                f'cavity, above SOLVENT_RI_RESIDUAL_MAX = '
                f'{SOLVENT_RI_RESIDUAL_MAX}: use an auxiliary set with the '
                f'orbital basis\'s diffuse functions')
        return residual

    def dynamic_factor(self, omega):
        """g(iw) = Omega_p^2 / (w^2 + Omega_p^2), the share of the reaction
        field left at imaginary frequency w, or 1 with no pole energy.

        `aux_kernel` is the reaction field at eps_inf, which is the w -> 0
        amplitude of the solvent's electronic response and not its value at
        every frequency. A correlation energy integrates over all of them, and
        above the solvent's own absorption there is no oscillator strength left
        to screen with, so the dressed interaction is v + g(iw) vtilde. The
        excitation energies are unaffected: they see the reaction field at the
        excitation's own frequency, which is what eps_inf already describes.

        Refused in equilibrium: the correlation integral is over the solvent's
        ELECTRONIC fluctuations, which the slow orientational polarization of
        an equilibrium excited state is not part of. A dRPA ground state takes
        the non-equilibrium object.
        """
        if self.equilibrium:
            raise ValueError(
                'an equilibrium continuum carries the static response of a '
                'relaxed excited state; a correlation energy integrates the '
                'electronic response over frequency and must take the '
                'non-equilibrium environment (eps_inf, omega_p)')
        if self.omega_p is None:
            return np.ones_like(np.asarray(omega, float))
        return dynamic_screening_factor(omega, self.omega_p)

    def whitened_transform(self, mol, mf):
        """T with (B -> T B) turning a Coulomb-fitted RI factor into a
        (v + vtilde)-fitted one.

        With E_P,pq = (P|pq), J_PQ = (P|Q) and the RI-V ansatz that every pair
        density is replaced by its Coulomb-metric fit c = J^-1 E, substituting
        v -> v + vtilde changes only the auxiliary-basis metric:

            (pq|v + vtilde|rs) = c_pq^T (J + vtilde_aux) c_rs .

        pyscf's cderi is B = L^-1 E with L the lower Cholesky factor of J, so
        c = L^-T B and the whole substitution collapses to a single naux x naux
        congruence of the *whitened* Coulomb metric (which is the identity in
        the gas phase, hence T = I when vtilde = 0):

            (pq|v + vtilde|rs) = B_pq^T (I + M) B_rs ,  M = L^-1 vtilde_aux L^-T
            T = (I + M)^(1/2) .

        Every DF consumer downstream sees a plain three-index factor whose
        square is the interaction.
        """
        auxmol = auxmol_of(mf, mol)
        key = auxmol_key(auxmol)
        if key in self._transform_cache:
            return self._transform_cache[key]

        j2c = auxmol.intor('int2c2e')
        try:
            low = scipy.linalg.cholesky(j2c, lower=True)
        except scipy.linalg.LinAlgError as err:
            raise RuntimeError(
                f"the auxiliary Coulomb metric of {auxmol.basis} is not "
                f"positive definite, so pyscf's cderi did not come from a "
                f"Cholesky factorization and the whitened transform below "
                f"would be built against the wrong factor. Use a "
                f"better-conditioned auxiliary basis, or run without DF.") from err
        _verify_cderi_is_cholesky(mol, mf, auxmol, low)

        v_tilde = self.aux_kernel(auxmol)
        M = scipy.linalg.solve_triangular(low, v_tilde, lower=True)
        M = scipy.linalg.solve_triangular(low, M.T, lower=True).T
        M = 0.5 * (M + M.T)

        w, U = np.linalg.eigh(np.eye(M.shape[0]) + M)
        if w.min() < _MIN_SCREENED_METRIC_EIGENVALUE:
            raise RuntimeError(
                f"the screened Coulomb metric I + M has a smallest eigenvalue "
                f"of {w.min():.3e}, i.e. the PCM reaction field over-screens "
                f"the bare interaction to the point of making it indefinite. "
                f"v + vtilde must stay a positive kernel. Check eps={self.eps} "
                f"and the cavity (lebedev_order/vdw_scale).")
        transform = (U * np.sqrt(w)) @ U.T
        self._transform_cache[key] = transform
        return transform

    # ---- the Environment contract -----------------------------------------

    #: Both halves of the reaction field's nuclear derivative are built:
    #: `aux_kernel_adjoint` for the dressed metric and
    #: `static_self_energy_adjoint` for the static reaction field, on the
    #: bilinear cavity derivative of `pcm_derivatives`.
    differentiable = True
    screens = True

    def state_specific_term(self):
        """None: this medium carries no classical state-specific term; what a
        state's density does to it is inside its excitation energy."""
        return None

    @property
    def pcm(self):
        """The pySCF PCM object of this medium's cavity, at its optical
        constant: the surface, its settings and the matrices pySCF built."""
        return self._pcm

    def for_geometry(self, mol):
        """The same continuum around the atoms of `mol`.

        The cavity moves with the atoms, so a displaced geometry needs its own
        surface; `_check_mol` compares only natm and nao and would let the
        reference cavity pass silently. The same molecule object gets itself.
        """
        if mol is self.mol:
            return self
        return self._rebuilt(mol, self.equilibrium)

    def equilibrium_partner(self):
        """This continuum with the excitation's response at eps_static.

        The same solvent, cavity and ground state; only the constant the
        response is built at moves, from eps_inf to eps_static. Built once per
        object; `for_geometry` of the partner keeps it in equilibrium.
        """
        if self.equilibrium:
            return self
        partner = getattr(self, '_equilibrium_partner', None)
        if partner is None:
            partner = self._equilibrium_partner = self._rebuilt(self.mol, True)
        return partner

    def non_equilibrium_partner(self):
        """This continuum with the response at eps_inf: the solvent's ELECTRONIC
        response, which is all that screens a correlation energy's fluctuations.

        The same solvent, cavity, ground state and pole energy. A ground-state
        correlation energy reads this in either mode: the slow polarization
        cannot follow a fluctuation, and in equilibrium it relaxes around the
        excitation's density difference, which only the excitation carries.
        Built once per object; the non-equilibrium object is its own.
        """
        if not self.equilibrium:
            return self
        partner = getattr(self, '_non_equilibrium_partner', None)
        if partner is None:
            partner = self._non_equilibrium_partner = self._rebuilt(self.mol,
                                                                    False)
        return partner

    def _rebuilt(self, mol, equilibrium):
        """This continuum's settings around `mol`, in or out of equilibrium;
        an eps_static given beside a solvent name travels with it."""
        dielectric = (dict(solvent=self.solvent) if self.solvent is not None
                      else dict(eps=self.eps_optical, allow_static_eps=True))
        return SolventScreening(mol, method=self.method, omega_p=self.omega_p,
                                equilibrium=equilibrium,
                                eps_static=self.eps_static,
                                frozen_polarization=self.frozen_polarization,
                                **dielectric, **self._cavity)

    def mean_field(self, mol, scf_factory, numerics):
        """The factory's mean field inside the ground-state reaction field.

        Non-equilibrium solvation is two dielectric constants, not one. The
        ground state relaxes in a continuum at eps_static, because the solvent
        nuclei have had time to reorient around it; only the response to a fast
        excitation is optical, and that is the vtilde this class hands out
        everywhere else. Duchemin, Guido, Jacquemin and Blase, Chem. Sci. 9,
        4430 (2018) split a solvatochromic shift into those two, and for a
        local excitation the ground-state half is the larger one: of the
        +0.252 eV water puts on acrolein's n->pi*, their BSE assigns +0.232 to
        it. Leaving it out is their frozen-polarization Omega_0, not Omega.

        A factory that already converged its own PCM at eps_static is returned
        as it is, so the reaction field is applied once; one at any other
        constant relaxed a different ground state and raises. Otherwise the mean
        field is wrapped and re-converged from its own density, through
        `distributed_mean_field`: serially that is the wrapped `kernel()`;
        under ranks every rank runs pyscf's loop against the distributed J/K
        and quadrature the factory's SCF left on the mean field, with the
        reaction field rank 0's on every rank (`distributed_fock`).
        The factory's SCF is then a prelude (`distributed_df.scf_prelude`):
        only its density is used, so a factory's mean field marked as one
        (`distributed_df.mark_prelude`) is converged to the run's
        `numerics.scf.prelude_tol`, the SCF in the continuum to its own
        thresholds. Both are converged on `numerics`.

        The optical response is not attached to the returned mean field: a
        gradient chain or surface carries this object itself. A caller handing
        the mean field to `calc_qp_energy` attaches it
        (`Base.environment_seam.attach_environment(mf, self)`); without it the
        quasiparticles are gas-phase GW on a solvated SCF.
        """
        numerics = required_numerics(numerics, 'SolventScreening.mean_field')
        if self.eps_static is None:
            mf = scf_factory(mol)
        else:
            # its density alone starts the SCF in the continuum
            with scf_prelude(numerics):
                mf = scf_factory(mol)
        if hasattr(mf, 'with_solvent'):
            self.check_ground_state_continuum(mf.with_solvent)
            bound_pyscf_pcm_blocks(mf.with_solvent)
            return mf
        if self.eps_static is None:
            if self.frozen_polarization:
                return mf
            raise ValueError(
                'no eps_static: the ground state would be left in the gas '
                'phase with only the optical response modelled -- the frozen-'
                'polarization limit, not non-equilibrium solvation. Pass '
                'eps_static (or a solvent name) to relax the SCF in the '
                'continuum, or declare frozen_polarization=True.')
        wrapped = (pyscf_solvent.PCM(mf) if self.cavity_atoms is None
                   else pyscf_solvent.PCM(mf, self.new_pcm(mf.mol)))
        wrapped.with_solvent.method = self.method
        wrapped.with_solvent.eps = self.eps_static
        factorize_once(wrapped.with_solvent)
        wrapped.with_solvent.lebedev_order = self._cavity['lebedev_order']
        wrapped.with_solvent.vdw_scale = self._cavity['vdw_scale']
        wrapped.with_solvent.r_probe = self._cavity['r_probe']
        wrapped.with_solvent.radii_table = pcm_radii_table(self._cavity)
        hook = getattr(mf, 'force_hook', None)
        if hook is not None:
            # an ISDF mean field's force is bound to the unwrapped object: the
            # hook it carries rebinds it to the wrapped one
            hook(wrapped)
        # pyscf's own PCM force and Hessian block by max_memory alone
        bound_pyscf_pcm_blocks(wrapped.with_solvent)
        with blas_single_threaded():
            distributed_mean_field(wrapped, dm0=mf.make_rdm1(),
                                   numerics=numerics)
        if not wrapped.converged:
            raise RuntimeError(
                f'the SCF did not re-converge inside PCM(eps = '
                f'{self.eps_static}); no ground state follows from it')
        return wrapped

    def static_partner(self):
        """This continuum answering at eps_static: the same cavity, the slow response.

        Non-equilibrium solvation has two dielectric constants on one solute
        boundary. The optical response (this object) is what follows a fast
        excitation; the static one is what the ground state relaxes in and what
        an ion reaches once the solvent nuclei have reoriented around it. A
        quantity that needs both (the equilibrium correction of a charged
        state, the outer-sphere reorganization energy) takes the partner from
        here so the two share every cavity setting by construction. Adiabatic
        (no omega_p): a static response has no frequency to die off at. Built
        once per object; `for_geometry` builds a new object, and a new partner
        with it.
        """
        if self.eps_static is None:
            raise ValueError(
                'no eps_static on this environment, so there is no static '
                'response to pair with the optical one; pass eps_static (a '
                'named solvent supplies it).')
        partner = getattr(self, '_static_partner', None)
        if partner is None:
            partner = SolventScreening(self.mol, eps=self.eps_static,
                                       method=self.method,
                                       allow_static_eps=True,
                                       eps_static=self.eps_static,
                                       **self._cavity)
            self._static_partner = partner
        return partner

    def check_ground_state_continuum(self, with_solvent):
        """Refuse a mean field whose PCM is not this environment's ground state.

        The ground state relaxes at eps_static and the response is optical, but
        both must sit on one cavity: a reaction field converged with another
        method, Lebedev order, sphere scale or radius table describes a
        different solute boundary, and the optical response would then be added
        on top of a ground state it does not belong to. eps is compared only
        against eps_static, and only when one is set.
        """
        mismatched = []
        if (self.eps_static is not None
                and abs(with_solvent.eps - self.eps_static) > 1e-8):
            mismatched.append(f'eps {with_solvent.eps} vs eps_static '
                              f'{self.eps_static}')
        if str(with_solvent.method).upper() != str(self.method).upper():
            mismatched.append(f'method {with_solvent.method} vs {self.method}')
        for name in ('lebedev_order', 'vdw_scale', 'r_probe'):
            theirs, ours = getattr(with_solvent, name, None), self._cavity[name]
            if theirs is not None and ours is not None and \
                    abs(float(theirs) - float(ours)) > 1e-12:
                mismatched.append(f'{name} {theirs} vs {ours}')
        theirs = getattr(with_solvent, 'radii_table', None)
        if theirs is None:
            theirs = cavity_radii(dict(vdw_scale=with_solvent.vdw_scale,
                                       r_probe=with_solvent.r_probe))
        theirs, ours = np.asarray(theirs, float), cavity_radii(self._cavity)
        n = min(len(theirs), len(ours))
        if not np.allclose(theirs[:n], ours[:n], equal_nan=True):
            mismatched.append('radii_table differs')
        theirs = getattr(with_solvent, 'cavity_atoms', None)
        if (theirs is None) != (self.cavity_atoms is None) or (
                theirs is not None and (
                    [s for s, _ in theirs] != [s for s, _ in self.cavity_atoms]
                    or not np.allclose([x for _, x in theirs],
                                       [x for _, x in self.cavity_atoms]))):
            mismatched.append('the enclosed shell differs')
        if mismatched:
            raise ValueError(
                'the mean field converged its SCF inside a different continuum '
                'than this environment describes (' + '; '.join(mismatched) +
                '): the optical response would be added on top of a ground '
                'state that belongs to another cavity. Build both from one '
                'SolventScreening (its mean_field method), or match them.')

    def static_self_energy(self, mf, mol=None):
        """Sigma^solv of `cohsex_correction` in the MO basis of `mf`.

        RHF: one (nmo, nmo) array. UHF: an (alpha, beta) pair, each from its
        own coefficients and occupation. Never None for a continuum: the term
        is not optional (see __init__).
        """
        mol = mol if mol is not None else mf.mol
        mo_coeff = mf.mo_coeff
        if isinstance(mo_coeff, (tuple, list)) or np.asarray(mo_coeff).ndim == 3:
            mo_a, mo_b = mo_coeff
            nocc_a, nocc_b = mf.nelec
            return (self.cohsex_correction(mol, mo_a, nocc_a),
                    self.cohsex_correction(mol, mo_b, nocc_b))
        require_closed_shell_or_unrestricted(mf, 'the static solvent self-energy',
                                             mol=mol)
        return self.cohsex_correction(mol, mo_coeff, mol.nelectron // 2)

    def aux_kernel_adjoint(self, auxmol, v_bar):
        """(natm, 3) of d/dR Tr[v_bar^T vtilde_aux], the adjoint held fixed.

        vtilde_aux = A Q A^T with A = `aux_grid_potential` (naux, ngrids) and
        Q = `response_matrix`, so the geometry enters twice: through the
        auxiliary functions and cavity charges that A is an integral between,
        and through the cavity response Q itself.

            d/dR Tr[Y A Q A^T] = 2 sum_Pk L[P,k] dA[P,k]/dR + Tr[Z dQ]
            L = Y A Q                       (naux, ngrids)
            Z = A^T Y A                     rank <= naux, never formed

        Only the symmetric part of `v_bar` can survive, vtilde_aux being
        symmetric. The rank of Z is what keeps this cubic: it is carried as the
        factor pair (A, Y A) and handed to the bilinear solver derivative as a
        batch of naux vector pairs, so no ngrids^2 adjoint is ever built.
        """
        A = self.aux_grid_potential(auxmol)                # (naux, ngrids)
        Y = 0.5 * (np.asarray(v_bar, float) + np.asarray(v_bar, float).T)
        Q = self.response_matrix()
        B = Y @ A                                          # (naux, ngrids)

        # Tr[Z dQ] with Z = A^T Y A and Q = sym(K^-1 R): the symmetrization
        # makes it the average of the two orderings of the same bilinear form.
        de = 0.5 * (solver_bilinear_gradient(self._pcm, A, B)
                    + solver_bilinear_gradient(self._pcm, B, A))
        # 2 L : dA/dR, both centres of the two-centre integral
        de += 2.0 * self._aux_potential_gradient(auxmol, (Y @ A) @ Q.T)
        return de

    def aux_density_potential(self, auxmol, p):
        """(ngrids,) the potential on the cavity of the electron density
        sum_P p_P chi_P, the electrons' sign in it."""
        return -(np.asarray(p, float) @ self.aux_grid_potential(auxmol))

    def aux_charge_potential(self, auxmol, q):
        """(naux,) the potential of the charges q on the cavity on each
        auxiliary function as an electron density: l with l . p = q . V[p],
        V[p] the `aux_density_potential`."""
        return -(self.aux_grid_potential(auxmol) @ np.asarray(q, float))

    def aux_charge_force(self, auxmol, p, q):
        """(natm, 3) of d/dR [q . V] at fixed p and q, V the
        `aux_density_potential` of p and q charges on the cavity."""
        return -self._aux_potential_gradient(auxmol, np.multiply.outer(p, q))

    def _aux_potential_gradient(self, auxmol, L):
        """(natm, 3) of sum_Pk L[P,k] dA[P,k]/dR for A = (chi_P | g_k).

        Two centres move independently: the auxiliary function rides its own
        atom through `auxmol.aoslice_by_atom`, and the smeared cavity charge
        rides the atom that owns its surface point through `gslice_by_atom`.
        pyscf's `int2c2e_ip1` differentiates the first argument and carries its
        -d/dR convention, so both slots are taken with the same intor and the
        arguments swapped, and both enter with a minus.
        """
        fakemol = self._fakemol()
        gridslice = self._pcm.surface['gslice_by_atom']
        de = np.zeros((self.mol.natm, 3))

        # d/d(auxiliary centre): (3, naux, ngrids)
        dA_aux = gto.mole.intor_cross('int2c2e_ip1', auxmol, fakemol)
        per_aux = np.einsum('xPk,Pk->Px', dA_aux, L, optimize=True)
        for ia, (_, _, p0, p1) in enumerate(auxmol.aoslice_by_atom()):
            de[ia] -= per_aux[p0:p1].sum(axis=0)

        # d/d(charge centre): (3, ngrids, naux)
        dA_chg = gto.mole.intor_cross('int2c2e_ip1', fakemol, auxmol)
        per_pt = np.einsum('xkP,Pk->kx', dA_chg, L, optimize=True)
        de -= by_atom(per_pt, gridslice)
        return de

    def static_self_energy_skeleton(self, mol, mo_coeff, nocc, weights):
        """(natm, 3) of d/dR sum_p w_p Sigma^solv_pp at fixed orbitals.

        Folding the weights into Gamma = sum_p w_p C_p C_p^T and the occupancy
        signs into M = C diag(s) C^T, s = +1 virtual and -1 occupied, the
        weighted trace is

            sum_p w_p Sigma^solv_pp
                = 1/2 sum_kk' Q[k,k'] Tr[Gamma v_k M v_k']

        which moves with the nuclei through the cavity response Q and through
        the grid potentials v_k. Both terms are here; the orbital response,
        which is what makes C itself geometry-dependent, is `..._response` and
        is a separate object because it has to reach the Lagrangian, not the
        skeleton.

        M is written from the coefficients rather than as S^-1 - 2 P_occ: with
        the orbitals frozen the two are identical, and this form carries no
        overlap derivative to get wrong.
        """
        v_ao = self.ao_grid_potential(mol)                    # (nao, nao, ng)
        C = np.asarray(mo_coeff, float)
        w = np.zeros(C.shape[1])
        w[:len(np.atleast_1d(weights))] = np.atleast_1d(weights)
        signs = np.ones(C.shape[1])
        signs[:nocc] = -1.0
        Gamma = (C * w) @ C.T
        M = (C * signs) @ C.T
        Q = self.response_matrix()

        # --- dQ/dR. Z[k,k'] = 1/2 Tr[Gamma v_k M v_k'] is symmetric and of
        # rank at most rank(Gamma) * rank(M), so it is carried as that outer
        # product of vectors and never formed.
        gv, gU = np.linalg.eigh(Gamma)
        mv, mU = np.linalg.eigh(M)
        keep_g = np.abs(gv) > 1e-12 * max(np.abs(gv).max(), 1.0)
        gv, gU = gv[keep_g], gU[:, keep_g]
        half = np.einsum('mr,mnk->rnk', gU, v_ao, optimize=True)
        a = np.einsum('rnk,ns->rsk', half, mU, optimize=True)  # gamma_r^T v_k mu_s
        a = a.reshape(-1, self.ngrids)
        scale = np.outer(gv, mv).ravel()
        de = 0.5 * solver_bilinear_gradient(self._pcm, a * scale[:, None], a)

        # --- dv/dR. The two v factors are equivalent under the trace, so one
        # of them carries the whole derivative at twice the weight. The order
        # of the three matrices is not free: differentiating the first v in
        # Tr[Gamma v_k M v_j] leaves M v_j Gamma, not Gamma M v_j.
        vQ = np.tensordot(v_ao, Q, axes=(2, 1))               # sum_j v_j Q[k,j]
        G = np.einsum('rs,smk,mn->rnk', M, vQ, Gamma, optimize=True)
        de += self._grid_potential_gradient(mol, G)

        # --- dS/dR through the completeness half of M. Summing over every
        # orbital makes that half C C^T = S^-1, which moves with the nuclei
        # even though the coefficients are held fixed. Freezing C hides this
        # term from a finite difference that also freezes C, and leaves the
        # chain short by an atom-dependent amount.
        P = 0.5 * self.vtilde_mediated(mol, Gamma)            # dF/dM
        Sinv = np.linalg.inv(mol.intor('int1e_ovlp'))
        de += self._overlap_gradient(mol, Sinv @ P @ Sinv)
        return de

    def _overlap_gradient(self, mol, W):
        """(natm, 3) of d/dR Tr[W S^-1]-style term: -Tr[W dS/dR], W symmetric.

        `int1e_ipovlp` differentiates the bra and carries pyscf's -d/dR, so the
        ket slot is the transpose and the pair enters once per atom.
        """
        ds = mol.intor('int1e_ipovlp')                        # (3, nao, nao)
        Ws = W + W.T
        de = np.zeros((mol.natm, 3))
        per_ao = np.einsum('xmn,mn->mx', ds, Ws, optimize=True)
        for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
            de[ia] += per_ao[p0:p1].sum(axis=0)
        return de

    def _grid_potential_gradient(self, mol, G):
        """(natm, 3) of sum_k G[mu,nu,k] dv_k[mu,nu]/dR for v = (mu nu | g_k).

        Three centres move: the two AO slots, through `int3c2e_ip1`, and the
        smeared charge, through `int3c2e_ip2`. pyscf hands back -d/dR for both.
        The grid is walked in `cavity_blocks`: one (3, nao, nao, ngrids) call
        passes libcint's int-sized index at ~90 atoms in cc-pVDZ.
        """
        gridslice = self._pcm.surface['gslice_by_atom']
        de = np.zeros((mol.natm, 3))
        per_ao = np.zeros((mol.nao, 3))
        per_pt = np.zeros((self.ngrids, 3))
        for k0, k1 in cavity_blocks(mol.nao, self.ngrids, comp=3):
            fakemol = self._fakemol(slice(k0, k1))
            Gk = G[:, :, k0:k1]
            Gs = Gk + Gk.transpose(1, 0, 2)    # the two AO slots are equivalent
            ip1 = pyscf_df.incore.aux_e2(mol, fakemol, intor='int3c2e_ip1',
                                         aosym='s1', comp=3)
            per_ao += np.einsum('xmnk,mnk->mx', ip1, Gs, optimize=True)
            del ip1
            ip2 = pyscf_df.incore.aux_e2(mol, fakemol, intor='int3c2e_ip2',
                                         aosym='s1', comp=3)
            per_pt[k0:k1] = np.einsum('xmnk,mnk->kx', ip2, Gk, optimize=True)
            del ip2
        for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
            de[ia] -= per_ao[p0:p1].sum(axis=0)
        de -= by_atom(per_pt, gridslice)
        return de

    def vtilde_mediated(self, mol, x):
        """sum_kk' Q[k,k'] v_k x v_k', the reaction field's exchange-like build.

        The one operator this environment contributes. It is not the mean-field
        response kernel: the reaction field carries no Coulomb and no
        exchange-correlation, only vtilde, so `response_kernel` must not stand
        in for it.
        """
        v_ao = self.ao_grid_potential(mol)
        vx = np.einsum('mnk,nr->mrk', v_ao, np.asarray(x, float), optimize=True)
        vQ = np.tensordot(v_ao, self.response_matrix(), axes=(2, 1))
        return np.einsum('mrk,rsk->ms', vx, vQ, optimize=True)

    def static_self_energy_operator(self, mol, mo_coeff, nocc):
        """Sigma^solv as an AO operator: 1/2 [vtilde-mediated](S^-1 - D_AO).

        `cohsex_correction` is its MO diagonal. Writing it this way is what
        exposes the density dependence the orbital response needs: the whole
        occupancy structure sits in one matrix, M = S^-1 - D_AO, and the
        operator is linear in it.
        """
        C = np.asarray(mo_coeff, float)
        signs = np.ones(C.shape[1])
        signs[:nocc] = -1.0
        return 0.5 * self.vtilde_mediated(mol, (C * signs) @ C.T)

    def static_self_energy_response(self, mol, mo_coeff, nocc, weights):
        """Orbital-rotation gradient of sum_p w_p Sigma^solv_pp.

        The same two terms as `qp_xc_correction_Y`: one from the two-sided MO
        transform, and one from the operator's own density dependence. Sigma^solv
        is linear in M = S^-1 - D_AO, so its density response is
        dO(x) = -1/2 [vtilde-mediated](x), which is why the second term carries
        the opposite sign to the first and lands only on the occupied columns.

        Must enter the Lagrangian before the multiplier solve: it shares Lambda
        with every other orbital-response contribution.
        """
        C = np.asarray(mo_coeff, float)
        w = np.zeros(C.shape[1])
        w[:len(np.atleast_1d(weights))] = np.atleast_1d(weights)
        gs = np.diag(w)
        g_ao = C @ gs @ C.T
        o_mo = C.T @ self.static_self_energy_operator(mol, C, nocc) @ C
        Y = 2.0 * (o_mo @ gs)
        d_o = -0.5 * self.vtilde_mediated(mol, g_ao)
        Y[:, :nocc] += 4.0 * (C.T @ d_o @ C)[:, :nocc]
        return Y

    def static_self_energy_adjoint(self, mf, weights):
        """(Y_extra, skeleton) of sum_p w_p Sigma^solv_pp, the protocol's order.

        The Y has to reach the Lagrangian before the multiplier solve, because
        it shares Lambda with every other orbital-rotation contribution; the
        skeleton is already a force.
        """
        mol = mf.mol
        mo_coeff = np.asarray(mf.mo_coeff, float)
        if mo_coeff.ndim == 3:
            raise NotImplementedError(
                'the solvated static self-energy adjoint is restricted-only, '
                'like its consumers')
        nocc = mol.nelectron // 2
        return (self.static_self_energy_response(mol, mo_coeff, nocc, weights),
                self.static_self_energy_skeleton(mol, mo_coeff, nocc, weights))

    # ---- housekeeping -----------------------------------------------------

    def _check_mol(self, mol):
        if mol.nao != self.mol.nao or mol.natm != self.mol.natm:
            raise ValueError(
                f"screening was built for a molecule with {self.mol.natm} "
                f"atoms / {self.mol.nao} AOs but is being asked for integrals "
                f"over one with {mol.natm} / {mol.nao}. Re-attach the "
                f"screening to the mean field you are actually running.")

    def __repr__(self):
        label = f"solvent={self.solvent!r}, " if self.solvent else ""
        shell = (f", shell={len(self.cavity_atoms)} atoms"
                 if self.cavity_atoms is not None else "")
        kind = 'static, equilibrium' if self.equilibrium else 'optical'
        return (f"SolventScreening({label}eps={self.eps:.4f} ({kind}), "
                f"method={self.method!r}, ngrids={self.ngrids}{shell})")


def _verify_cderi_is_cholesky(mol, mf, auxmol, low):
    """Assert mf's cderi really is L^-1 (P|mu nu) for the L we just built.

    whitened_transform's algebra is exact for that convention and *silently
    wrong* for any other choice of fitting factor X with X^T X = J^-1 (they
    differ by an orthogonal rotation of the auxiliary index, which leaves the
    gas-phase ERIs invariant and so cannot be caught by any ERI check). One
    AO pair is enough to pin the rotation down, so this costs a single
    int3c2e shell block.
    """
    cderi_head = next(iter(mf.with_df.loop(blksize=auxmol.nao)))
    naux = auxmol.nao
    if cderi_head.shape[0] > naux:
        raise RuntimeError(
            f"cderi has more auxiliary vectors ({cderi_head.shape[0]}) than "
            f"the auxiliary basis has functions ({naux})")
    got = np.zeros(naux)
    offset = 0
    for block in mf.with_df.loop(blksize=naux):
        # _cderi is packed s2ij over AO pairs; column 0 is the (0,0) pair.
        got[offset:offset + block.shape[0]] = block[:, 0]
        offset += block.shape[0]
    if offset != naux:
        raise RuntimeError(
            f"cderi has {offset} auxiliary vectors but the auxiliary basis has "
            f"{naux}: pyscf dropped linearly dependent auxiliary functions, so "
            f"its fitting factor is not the Cholesky factor of int2c2e that "
            f"whitened_transform inverts against. Use a better-conditioned "
            f"auxiliary basis, or run the dense (df=False) route.")

    e3c = pyscf_df.incore.aux_e2(mol, auxmol, intor='int3c2e', aosym='s1',
                                 shls_slice=(0, 1, 0, 1, 0, auxmol.nbas))
    expected = scipy.linalg.solve_triangular(low, e3c[0, 0], lower=True)
    scale = max(np.abs(expected).max(), 1.0)
    if not np.allclose(got, expected, rtol=0, atol=1e-8 * scale):
        raise RuntimeError(
            f"mf.with_df's fitting factor is not L^-1 (P|mu nu) for the "
            f"Cholesky L of int2c2e (max deviation "
            f"{np.abs(got - expected).max():.3e}). whitened_transform's "
            f"algebra assumes pyscf's default DF convention; this mean field "
            f"uses a different one, so screening it through the DF route "
            f"would be silently wrong. Run the dense (df=False) route.")


# ---- attachment: one object on mf, consulted by both integral chokepoints --

def attach_solvent_screening(mf, eps=None, solvent=None, method='IEF-PCM',
                             mol=None, **kwargs):
    """Make every post-SCF two-electron integral this code hands out use
    v + vtilde instead of v, and return `mf`.

    This is a *post-SCF* substitution: it does not touch mf's orbitals, orbital
    energies or Fock matrix. Ground-state polarization belongs in the SCF via
    pyscf's own `solvent.PCM(mf)` at the static eps; this adds the optical
    response of the solvent to the correlated part, the non-equilibrium
    split of the paper (its Section II D).

    Keyword arguments go to SolventScreening.
    """
    screening = SolventScreening(mol if mol is not None else mf.mol,
                                 eps=eps, solvent=solvent, method=method,
                                 **kwargs)
    if hasattr(mf, 'with_solvent'):
        screening.check_ground_state_continuum(mf.with_solvent)
    return attach_environment(mf, screening)


def detach_solvent_screening(mf):
    """Drop the screening, returning mf to gas-phase integrals."""
    mf.with_screening = None
    return mf


def symmetrized_response(pcmobj):
    """Q = (K^-1 R + (K^-1 R)^T) / 2 of a built pyscf PCM: q = Q v, pyscf's
    symmetrized apparent-surface-charge response."""
    K = pcmobj._intermediates['K']
    R = pcmobj._intermediates['R']
    KiR = np.linalg.solve(K, R)
    return 0.5 * (KiR + KiR.T)
