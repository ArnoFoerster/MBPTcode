"""The mean field's own energy as a potential-energy surface.

`MeanFieldSurface` is the ground-state surface every walk and Hessian of the
property layer can take: no excited-state machinery, and of the frozen
conventions only those of the ISDF-K fit (its pair layout, and on pivoted
AO-product points, or wherever an atom's covariant frame is degenerate, the
reference's frames and selection).
`mean_field_force` is its force, the one definition the property layer's
convergence checks read too, with the motion of a span cut at every
geometry (`span_response_force`).
"""
import numpy as np
from pyscf import scf as pyscf_scf

from src.Base.declaration import SurfacePhysics
from src.Base.factorization.distributed_isdf_jk import scf_pair_layout
from src.environments.environment import environment_label
from src.Base.environment_seam import resolve_environment
from src.Base.numerics.constants import OVERLAP_NULL_CUT, SPAN_RESPONSE_GAP_MIN
from src.Base.numerics.numerics import required_numerics
from src.Base.utils.timing import clocked
from src.Base.factorization.isdf_jk import (frozen_frames, frozen_pair_layout,
                                            held_canonical_count,
                                            interpolated_exchange,
                                            own_cut_span,
                                            reference_frames)
from src.Base.numerical_flags import flag
from src.gradients.hessian_engine import mean_field_hessian
from src.gradients.isdf_mean_field import mean_field_skeleton_force
from src.gradients.isdf_second_derivative import ranks_share_mean_field_columns
from src.gradients.orbital_tangents import (MOTangents,
                                            refuse_unsupported_mean_field)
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


class SpanGapTooSmall(ValueError):
    """The force of a span cut at every geometry asked where the cut sits in
    a gap of the overlap spectrum below SPAN_RESPONSE_GAP_MIN."""


def moving_span(mf):
    """The span record of a mean field solved in the canonical span cut at
    its own geometry (`isdf_jk.span_confined` outside `frozen_span`, or a cut
    `own_cut_span` counted), or None: the full basis, or a span frozen at
    another geometry, which does not turn with the overlap."""
    span = getattr(mf, 'span', None)
    if not span or span.get('frozen') or not span.get('n_dropped'):
        return None
    return span


def spin_focks(mf):
    """([F_s], [P_s]): the Fock matrix of each spin, the derivative of the
    reported energy in that spin's density, and the density, at the mean
    field's orbitals (cycle -1: no damping, shift or DIIS)."""
    dm = np.asarray(mf.make_rdm1())
    fock = mf.get_fock(dm=dm)
    if isinstance(mf, pyscf_scf.rohf.ROHF):
        return [np.asarray(fock.focka), np.asarray(fock.fockb)], list(dm)
    fock = np.asarray(fock)
    if fock.ndim == 3:
        return list(fock), list(dm)
    return [fock], [dm]


def span_response_force(mf):
    """(natm, 3) the force of a span cut at every geometry beyond the plain
    W.dS force, and the record of its gap; (None, None) where the span does
    not move (`moving_span`).

    The mean field is solved in the span of the n_kept largest eigenvectors
    U_k of the overlap S(R) (eigenvalues s). The span turns with the nuclei:
    its first-order change leaves it along the dropped eigenvectors U_d by
    A_dk = (U_d^T dS U_k)_dk / (s_k - s_d), and the orbitals follow it. The
    energy is stationary inside the span, so only that part of their motion
    counts, and with F_s the Fock matrix of spin s and P_s its density

        dE/dR - (plain force) = 2 sum_s sum_dk (U_d^T F_s P_s U_k)_dk A_dk.

    (U_d^T S P_s = 0, so the occupied-dropped Fock coupling is the whole
    orbital gradient outside the span.) Zero without a cut, and taken only
    where the relative gap (s_k - s_d) / s_k at the cut is at least
    SPAN_RESPONSE_GAP_MIN (`SpanGapTooSmall`). See 'A cut basis' in
    docs/methods/gradients.md.
    """
    span = moving_span(mf)
    if span is None:
        return None, None
    if isinstance(mf, pyscf_scf.ghf.GHF):
        raise NotImplementedError(
            'the force of a span cut at every geometry is written for '
            'restricted and unrestricted spin orbitals, not for a '
            'generalized Hartree-Fock or Kohn-Sham mean field')
    mol = mf.mol
    S = mol.intor('int1e_ovlp')
    s, U = np.linalg.eigh(S)
    nd = int(span['n_dropped'])
    nmo = int(np.shape(mf.mo_coeff)[-1])
    if nd + nmo != len(s):
        raise ValueError(
            f'the span record drops {nd} of {len(s)} overlap eigenvectors and '
            f'the mean field carries {nmo} orbitals: they do not describe '
            'one canonical span')
    gap = float(s[nd] - s[nd - 1])
    record = {'n_dropped': nd, 'smallest_kept_eigenvalue': float(s[nd]),
              'largest_dropped_eigenvalue': float(s[nd - 1]), 'gap': gap,
              'relative_gap': gap / float(s[nd]),
              'gap_min': SPAN_RESPONSE_GAP_MIN}
    if record['relative_gap'] < SPAN_RESPONSE_GAP_MIN:
        raise SpanGapTooSmall(
            f'the span keeps {nmo} of {len(s)} overlap eigenvectors, and at '
            f'this geometry its smallest kept eigenvalue {s[nd]:.3e} lies '
            f'{gap:.2e} above the largest dropped one {s[nd - 1]:.3e} '
            f'(relative gap {record["relative_gap"]:.3f}, below '
            f'SPAN_RESPONSE_GAP_MIN = {SPAN_RESPONSE_GAP_MIN}): the kept span '
            'turns at dS / gap and its energy is no smooth function over a '
            'step. Declare a cut inside a wider gap of the overlap spectrum, '
            'or the full basis.')
    Ud, Uk = U[:, :nd], U[:, nd:]
    focks, dms = spin_focks(mf)
    coupling = sum(Ud.T @ F @ P @ Uk for F, P in zip(focks, dms))
    coupling = 2.0 * coupling / (s[nd:][None, :] - s[:nd][:, None])
    M = Ud @ coupling @ Uk.T
    M = M + M.T
    # dS/dX_A = -(<d mu|nu> on A's rows) - its transpose
    ip = mol.intor('int1e_ipovlp')
    out = np.zeros((mol.natm, 3))
    for a, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        out[a] = -np.einsum('xpq,pq->x', ip[:, p0:p1], M[p0:p1])
    record['max_abs'] = float(np.abs(out).max())
    return out, record


@clocked('mean_field_force')
def mean_field_force(mf, numerics=None, held_span=False):
    """dE/dR of the energy this mean field reported, whatever built its exchange.

    The definition is `isdf_mean_field.mean_field_skeleton_force`, which keeps
    `grid_response`: pyscf defaults it to False, dropping d(becke weights)/dR,
    and that force breaks translational invariance by 8.1e-06 Ha/Bohr on
    water/cc-pVDZ/B3LYP against 4.2e-15 with it.

    A mean field solved in the canonical span cut at its own geometry
    (`moving_span`) is a function of the nuclei whose span turns with the
    overlap, and its force adds that motion (`span_response_force`): without
    it the force of benzene BHandHLYP/def2-TZVPP cut at 1e-4 misses the
    finite difference by 4.6e-6 Ha/Bohr. `held_span`: the caller solves every
    other geometry in this mean field's span (a chain's frozen span,
    `ReferenceMeanField`), which then does not turn, and the force is the
    plain one.

    Rank 0's force on every rank: pyscf's threaded GEMM adds its partial sums
    in thread-arrival order and its density-fitted gradient blocks by each
    process's free memory, so every rank's own call differs in its last bits.
    numerics: the run's, which the fitted metrics' factors are solved on.
    """
    force = mean_field_skeleton_force(mf, numerics)
    if not held_span:
        turn = span_response_force(mf)[0]
        if turn is not None:
            force = np.asarray(force) + turn
    return lockstep(force)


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
    INGREDIENTS = frozenset({'hessian', 'mean_field', 'physics'})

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
        # the number of orbitals of the mean field at mol0, which every
        # geometry holds (`held_count`): [] until read, then [count]
        self._count = []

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
        if at_reference and not self._count:
            self._count.append(int(np.shape(mf.mo_coeff)[-1]))
        mf = self.held_count(mf)
        if not self._layout:
            self._layout.append(scf_pair_layout(mf))
        if not self._frames:
            self._frames.append(surface_frames(mf))
        return self._mean_fields.put(mol, mf)

    def reference_count(self):
        """The number of orbitals of the mean field at mol0, which every
        geometry of this surface holds."""
        if not self._count:
            mf = self._mf0 if self._own else self._mean_field(self.mol0)
            if not self._count:
                self._count.append(int(np.shape(mf.mo_coeff)[-1]))
        return self._count[0]

    def held_count(self, mf):
        """`mf` holding the reference's count of orbitals, as the chains hold
        theirs (`ReferenceMeanField.held_count`). A mean field whose factory
        cut its basis by itself (fewer orbitals than AO functions and no span
        of MBPTcode's) is recorded as the canonical span at its geometry
        (`own_cut_span`), so its force carries the span's turning
        (`span_response_force`). Where its count is not the reference's it is
        warned about and flagged 'orbital_count_changed' and solved again
        from its own density in the canonical span of the reference's count
        at this geometry (`held_canonical_count`): one orbital space along
        the walk, never a refusal."""
        own_cut_span(mf)
        n0 = self.reference_count()
        n = int(np.shape(mf.mo_coeff)[-1])
        if n == n0:
            return mf
        span = getattr(mf, 'span', None) or {}
        # the cut the held count is recorded at (its own, else MBPTcode's)
        cut = span.get('cut') or OVERLAP_NULL_CUT
        flag('orbital_count_changed',
             f'the mean field at this geometry carries {n} orbitals and the '
             f'surface\'s reference {n0}: its SCF cut another number of '
             f'overlap directions here. It is solved again in the canonical '
             f'span of the reference\'s {n0} at this geometry.',
             RuntimeWarning, stacklevel=3)
        return held_canonical_count(mf, n0, cut, span.get('by', 'mbpt'))

    def _converged(self, mol):
        """The factory's mean field at `mol` in this environment, converged
        over the ranks, rank 0's on every rank; pyscf's own overlap cut not
        taken (`converged_factory`, `keep_every_direction`)."""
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

    def hessian(self, mol=None, mf=None):
        """(d2E/dR dR as (natm, natm, 3, 3), E, diagnostics), analytic
        (`hessian_engine.mean_field_hessian`), on exact, density-fitted or
        ISDF-K integrals. The gas phase; what is refused beyond
        that, `orbital_tangents.refuse_unsupported_mean_field` names."""
        what = 'MeanFieldSurface.hessian'
        mol, mf = self.mean_field(mol, mf)
        refuse_unsupported_mean_field(mf, what)
        with ranks_share_mean_field_columns(mf):
            hess = mean_field_hessian(
                mf, MOTangents(mf, None, self.scf_numerics))
        return lockstep(hess), float(mf.e_tot), {}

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
