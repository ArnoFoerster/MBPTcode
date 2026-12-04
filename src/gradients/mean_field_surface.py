"""The mean field's own energy as a potential-energy surface.

`MeanFieldSurface` is the ground-state surface every walk and Hessian of the
property layer can take: no excited-state machinery, and of the frozen
conventions only those of the ISDF-K fit (its pair layout, and on pivoted
AO-product points, or wherever an atom's covariant frame is degenerate, the
reference's frames and selection).
`mean_field_force` is its force, the one definition the property layer's
convergence checks read too.
"""
import numpy as np

from src.Base.declaration import SurfacePhysics
from src.Base.factorization.distributed_isdf_jk import scf_pair_layout
from src.environments.environment import environment_label
from src.Base.environment_seam import resolve_environment
from src.Base.numerics.numerics import required_numerics
from src.Base.factorization.isdf_jk import (frozen_frames, frozen_pair_layout,
                                            interpolated_exchange, reference_frames)
from src.gradients.isdf_mean_field import mean_field_skeleton_force
from src.Base.utils.parallel.mpi_grid import lockstep, lockstep_mean_field
from src.SingleReference.LinearResponse.rpa_energy import declared_ground_state
from src.gradients.evaluation import GeometryCache
from src.gradients.reference_mean_field import converged_factory
from src.gradients.surface import PotentialEnergySurface


def surface_frames(mf):
    """The frames a surface through `mf` freezes: `reference_frames` on any
    ISDF-K fit (its pivoted points riding on them on the AO-product test
    set), None for a mean field without one.

    Every geometry of the surface places its clouds on these frames turned
    with the whole molecule (`isdf_jk.FrozenFrames`), as an excited chain's
    reference mean field does. Each geometry's own covariant frames turn at
    the inverse gap of an atom's neighbour tensor where two of its
    eigenvalues are close (formaldehyde's carbon: about 19 rad/Bohr), and
    the ISDF-K energy depends on a cloud's orientation, so on those frames
    the surface wiggles on the scale of a walk's last steps."""
    if not interpolated_exchange(mf):
        return None
    return reference_frames(mf)


def mean_field_force(mf, numerics=None):
    """dE/dR of the energy this mean field reported, whatever built its exchange.

    The definition is `isdf_mean_field.mean_field_skeleton_force`, which keeps
    `grid_response`: pyscf defaults it to False, dropping d(becke weights)/dR,
    and that force breaks translational invariance by 8.1e-06 Ha/Bohr on
    water/cc-pVDZ/B3LYP against 4.2e-15 with it.

    Rank 0's force on every rank: pyscf's threaded GEMM adds its partial sums
    in thread-arrival order and its density-fitted gradient blocks by each
    process's free memory, so every rank's own call differs in its last bits.
    numerics: the run's, which the fitted metrics' factors are solved on.
    """
    return lockstep(mean_field_skeleton_force(mf, numerics))


class MeanFieldSurface(PotentialEnergySurface):
    """The mean field's own energy as a `PotentialEnergySurface`.

    The ground state needs no excited-state machinery. What it freezes is
    the ISDF-K fit's placement at mol0, its pair layout and its frames
    (`surface_frames`), which every geometry fits on; `refreeze` takes them
    again at the new reference. It lets `optimize` relax a ground state with
    neither geomeTRIC nor pyberny installed.

    The SCF is the only stage, and it is what the ranks divide: a factory that
    hands back a mean field built but not run leaves the convergence to
    `converged_factory`, where every rank runs pyscf's driver against the
    reduced J/K and quadrature, contributing its block of the auxiliary index
    and of the grid. A factory that converges its own is used as it is, its
    orbitals locked to rank 0's. Each rank forms the force from rank 0's
    orbitals and `mean_field_force` hands every rank rank 0's; the energy is
    the locked mean field's own.

    In a continuum (`environment`, a `SolventScreening`) every geometry's SCF
    is the environment's ground state, PCM at eps_static on a cavity rebuilt
    around that geometry (`for_geometry`), and the force is pyscf's PCM
    gradient of it, or the ISDF one completed with the reaction field's term.
    This is the surface for e.g. a UKS geometry of an ion in solvent, where no
    correlated surface reaches.
    """

    #: The ingredients this surface provides (`surface.INGREDIENT_DOCS`).
    INGREDIENTS = frozenset({'mean_field', 'physics'})

    def __init__(self, mol, scf_factory, mf=None, environment=None,
                 own=False, *, numerics):
        """`mf` is the reference mean field where the caller already has one;
        `numerics` the run's Numerics, which every SCF of this surface is
        converged on (`converged_factory`, the environment's `mean_field`).

        The declaration (which functional E_0 is, a property of the reference
        and not of a geometry) reads it, so a surface built without one
        converges its own the first time it is asked. With `own` it is also
        the mean field this surface evaluates at `mol` (the gas phase, where
        the factory's mean field is the reference), handed back by
        `mean_field(mol)` rather than converged again.
        """
        self.mol0 = mol
        self._scf = scf_factory
        # the run's Numerics, which every SCF of the surface converges on;
        # not `numerics`, which `potential_energy_surface` sets on every
        # surface to the settings it resolved
        self.scf_numerics = required_numerics(numerics, 'MeanFieldSurface')
        self._mf0 = mf
        self.environment = resolve_environment(environment, None)
        self._own = bool(own) and mf is not None
        # The ISDF-K pair layout of the factory's mean field at mol0, which
        # the mean field at every geometry of this surface fits on: [] until
        # read, then [layout], None for a mean field without an ISDF-K fit.
        self._layout = []
        # The frames of mol0's ISDF-K fit (and its pivoted points on the
        # AO-product test set), which every geometry of this surface places
        # its points on (`surface_frames`): [] until read, then [frames],
        # None for a mean field without an ISDF-K fit.
        self._frames = []
        # one SCF per geometry: the mean fields of the last ones evaluated
        self._mean_fields = GeometryCache()

    def _mean_field(self, mol):
        """The factory's mean field at `mol` in this surface's environment,
        converged over the ranks, its ISDF-K fit on the pair layout of mol0's
        (`pair_layout`); a geometry asked again gets the one it got."""
        held = self._mean_fields.get(mol)
        if held is not None:
            return held
        at_reference = np.array_equal(mol.atom_coords(),
                                      self.mol0.atom_coords())
        layout = (None if at_reference and not self._layout
                  else self.pair_layout())
        frames = (None if at_reference and not self._frames
                  else self.frozen_frames())
        with frozen_pair_layout(layout), frozen_frames(frames):
            mf = self._converged(mol)
        if not self._layout:
            self._layout.append(scf_pair_layout(mf))
        if not self._frames:
            self._frames.append(surface_frames(mf))
        return self._mean_fields.put(mol, mf)

    def _converged(self, mol):
        """The factory's mean field at `mol` in this environment, converged
        over the ranks, rank 0's on every rank."""
        return lockstep_mean_field(
            self.environment.for_geometry(mol).mean_field(
                mol, converged_factory(self._scf, self.scf_numerics),
                self.scf_numerics))

    def pair_layout(self):
        """The AO-pair columns the ISDF-K fit of the mean field at mol0
        kept, which every geometry of this surface fits on, so that its
        energy is one function of the nuclei and the force its derivative;
        a surface asked elsewhere first converges mol0's for it. None for a
        mean field without an ISDF-K fit. `refreeze` takes it again at the
        new reference."""
        if not self._layout:
            mf = (self._mf0 if self._own else
                  self._converged(self.mol0))
            self._layout.append(scf_pair_layout(mf))
        return self._layout[0]

    def frozen_frames(self):
        """The frames of mol0's ISDF-K fit, with its pivoted points on the
        AO-product test set (`surface_frames`), which every geometry of this
        surface places its points on, so the walk stands on one placement as
        an excited chain does; None for a mean field without an ISDF-K fit."""
        if not self._frames:
            mf = (self._mf0 if self._own else
                  self._mean_field(self.mol0))
            if not self._frames:
                self._frames.append(surface_frames(mf))
        return self._frames[0]

    def mean_field(self, mol=None, mf=None):
        """(mol, mf): the mean field this surface evaluates on: the factory's
        in this surface's environment, `mf` as given, or the reference
        geometry's own reference where the surface owns one."""
        mol = self.mol0 if mol is None else mol
        if mf is None and self._own and mol is self.mol0:
            return mol, self._mf0
        return mol, (self._mean_field(mol) if mf is None else mf)

    def scf_factory(self, mol):
        return self._scf(mol)

    @property
    def physics_ground_state(self):
        """E_0 = E_KS[xc], the mean field's own energy; 'hf' for Hartree-Fock."""
        if self._mf0 is None:
            self._mf0 = self._mean_field(self.mol0)
        return declared_ground_state(self._mf0, 'dft')

    @property
    def physics(self):
        """What this surface computes: E_0 alone, with no state on it, in
        the environment its SCF is converged in."""
        return SurfacePhysics(self.physics_ground_state, None,
                              environment_label(self.environment))

    def total_energy(self, mol=None, mf=None):
        mol = mol if mol is not None else self.mol0
        return float((mf or self._mean_field(mol)).e_tot)

    def total_gradient(self, mol=None, mf=None):
        mol = mol if mol is not None else self.mol0
        mf = mf or self._mean_field(mol)
        if np.array_equal(mol.atom_coords(), self.mol0.atom_coords()):
            # every other geometry places its points on the frames frozen
            # here, so the force here is taken on them too: one convention,
            # the energy's, at every point of the surface
            frames = surface_frames(mf)
            if not self._frames:
                self._frames.append(frames)
        return (np.asarray(mean_field_force(mf, self.scf_numerics)),
                float(mf.e_tot), {})

    def refreeze(self, mol, mf=None):
        """The surface at `mol`, which freezes the fit's placement there.

        mf: not read; the surface converges its own mean field at `mol`."""
        return MeanFieldSurface(mol, self._scf, environment=self.environment,
                                numerics=self.scf_numerics)

    def identity(self):
        """None: this surface freezes nothing that its forces could be told
        apart by (`surface_identity`)."""
        return None

    def label(self):
        return 'mean-field ground state'
