"""The reference mean field of a factor chain, and the one SCF per geometry
every evaluation of the chain stands on.

The gradient Lagrangian assumes the occupied-virtual Fock block vanishes, so
every mean field the chain reads is measured (`check_scf_quality`) and a
force on one above `scf_force_tol` warns and is flagged (`scf_flags`). A mean field returned
built but not run is converged over the ranks (`converged_factory`).
"""
import contextlib
import contextvars
import gc
import time
import weakref

import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (EVALUATION_CACHE_SIZE, SCF_GRAD_TOL,
                                         SCF_OPTIMIZATION_GRAD_TOL)
from src.Base.factorization.distributed_df import distributed_fock, distributed_mean_field
from src.Base.numerics.numerics import required_numerics
from src.Base.factorization.isdf_exchange_guard import guard_exchange
from src.Base.pyscf.pyscf_interface import require_closed_shell
from src.Base.pyscf.scf_convergence import SCFHistory, report_scf_outcome
from src.Base.factorization.distributed_isdf_jk import scf_pair_layout
from src.Base.factorization.isdf_jk import (FrozenFrames, frozen_frames,
                                            frozen_pair_layout, frozen_span,
                                            held_in_span, own_cut_span,
                                            record_has_points,
                                            keep_every_direction, reference_frames)
from src.Base.utils.parallel.mpi_grid import lockstep_mean_field
from src.gradients.evaluation import GeometryCache


#: (frames, pair layout) of the ISDF-K mean field a rebuild holds
#: (`held_scf_fit`), or None
_HELD_SCF = contextvars.ContextVar('held_scf_fit', default=None)


@contextlib.contextmanager
def held_scf_fit(frames, layout):
    """Every chain whose reference is converged inside places its ISDF-K
    points on `frames` (a `FrozenFrames` with its pivoted points, frozen at
    an earlier reference) and fits on `layout`, its pair layout, instead of
    pivoting and screening again at its own reference: a refreeze loop's
    pass 2 or later (`Base.curve_layout.fit_is_held`). With `frames` None
    (no ISDF-K fit) every reference is its own."""
    token = _HELD_SCF.set(None if frames is None else (frames, layout))
    try:
        yield
    finally:
        _HELD_SCF.reset(token)


def recorded_scf_fit(record):
    """(frames, context) for a chain read back from its record: the context
    converges its reference SCF on the recorded frames, pivoted points and
    pair layout (`held_scf_fit`), so a resume pivots nothing again. The
    recorded frames may be frozen at an earlier reference than the chain's:
    a refreeze loop's pass 2 or later rebuilt it on the fit it held, and the
    record restores that surface, not one pivoted afresh at its reference.
    A record without its frames and points (an older one, or no ISDF-K fit)
    gives frames None and the context `frozen_frames(None)`: the reference
    pivots its own, as before."""
    held = record.get('scf_frames')
    if not record_has_points(held):
        return None, frozen_frames(None)
    frames = FrozenFrames.from_record(held)
    return frames, held_scf_fit(frames, record.get('scf_layout'))


class ReferenceMeanField:
    """The reference mean field `mf0` and the mean field at every geometry
    the chain is evaluated at, each converged once in the chain's
    environment and measured once (`mean_field`, `residual_of`). The class
    using it sets `mol0`, `scf_factory`, `environment`, `nocc`, `phase` and
    the run's `Numerics` (under `NUMERICS_ATTR`), and calls `_init_reference`
    from its constructor."""

    #: The attribute the class using this holds the run's `Numerics` under: a
    #: chain's `settings`, which its setters replace
    #: (`chain_settings.chain_setting`). Every SCF reads it there, so no copy
    #: of it can go stale.
    NUMERICS_ATTR = 'settings'

    @property
    def scf_numerics(self):
        """The run's `Numerics`, which every SCF of the chain is converged on
        (`converged_factory`, the environment's `mean_field`)."""
        return required_numerics(getattr(self, self.NUMERICS_ATTR),
                                 type(self).__name__)

    def _init_reference(self, mol, scf_factory, mf):
        """Converge the reference mean field once, lock it to rank 0's, and
        freeze what every other geometry's SCF is solved in: its span, its
        atomic frames and (on the first displaced geometry) its pair layout."""
        t0 = time.perf_counter()
        held = _HELD_SCF.get()
        # a held fit's frames and layout; else whatever the caller froze
        # (a chain read back from its record) stands
        with self.phase('t_scf'), \
                (contextlib.nullcontext() if held is None
                 else frozen_frames(held[0])), \
                (contextlib.nullcontext() if held is None
                 else frozen_pair_layout(held[1])):
            self.mf0 = self.environment.mean_field(
                mol, converged_factory(
                    scf_factory if mf is None else (lambda _mol: mf),
                    self.scf_numerics), self.scf_numerics)
        # One reference on every rank from the start: what the chain reads off
        # mf0 directly must be rank 0's, and a given `mf=` may have been
        # converged on each rank alone.
        lockstep_mean_field(self.mf0)
        require_closed_shell(self.mf0, type(self).__name__, mol)
        # the reference's span, which every other geometry's SCF is solved in
        # (`frozen_span`); None for a mean field in the full basis. A
        # reference whose basis pyscf cut by itself is frozen the same way
        # (`own_cut_span`), so the cut is taken here once, not at every SCF
        self.span_basis = getattr(self.mf0, 'span_basis', None)
        if self.span_basis is None:
            self.span_basis = own_cut_span(self.mf0)
        # the atomic frames the reference's ISDF-K points sit on, which every
        # other geometry's SCF places its points on turned with the molecule
        # (`isdf_jk.frozen_frames`): a covariant frame near a degenerate
        # neighbour tensor turns at 1/gap and dimples the surface between
        # refreezes (formaldehyde's carbon, 18.9 rad/Bohr). A refreeze takes
        # its own at the new reference (from a refreeze loop's pass 2 the
        # surface's it is rebuilt from, `held_scf_fit`); None without an
        # ISDF-K fit.
        # A held fit (`held_scf_fit`) keeps the frames and points it was
        # converged on.
        self.scf_frames = (reference_frames(self.mf0) if held is None
                           else held[0])
        self.construction_seconds['mean_field'] = time.perf_counter() - t0
        t0 = time.perf_counter()
        self.scf_residual = check_scf_quality(self.mf0, self.nocc)
        self.construction_seconds['scf_quality'] = time.perf_counter() - t0
        # ONE SCF PER GEOMETRY: the mean fields of the last geometries
        # evaluated, the reference's among them, and each one's |F_ia|, by a
        # weak reference: one call of a solvation loop makes a mean field of
        # its own, and this list keeps none of them
        self._mean_fields = GeometryCache()
        self._mean_fields.put(mol, self.mf0)
        self._scf_residuals = [(weakref.ref(self.mf0), self.scf_residual)]
        # numerical flags of the mean fields read (`flag_scf_quality`): a
        # warned-about |F_ia| above `scf_force_tol` or an SCF that stopped
        # short, each {'where', 'residual', 'tol', 'coords'}
        self.scf_flags = []
        # the reference mean field's ISDF-K pair layout, read on the first
        # displaced geometry and shared by every shallow copy (`scf_layout`)
        self._scf_layout = ({} if held is None or held[1] is None
                            else {'layout': held[1]})

    def mean_field(self, mol=None, mf=None):
        """(mol, mf): the reference pair, or the SCF at another geometry,
        built in the chain's environment ONCE: a geometry asked again within
        the last EVALUATION_CACHE_SIZE gets the mean field it got before
        (`GeometryCache`, keyed by the nuclei), so the walk, its record and
        the ground state there stand on one SCF.

        The fresh one is converged over the ranks wherever the factory leaves
        it to them (`converged_factory`): a displaced geometry is a whole SCF,
        and it is the one stage of a walk that every rank would otherwise
        compute alone. Its |F_ia| is measured (`check_scf_quality`); one
        that stopped short (not converged, and |F_ia| above `scf_force_tol`)
        is warned about and flagged (`flag_scf_quality`, `scf_flags`), and so
        is any above `scf_force_tol` a force or coupling reads
        (`require_scf_quality`).
        A given `mf` of other nuclei than `mol` is refused: the kernels read
        `mol` and the skeletons `mf.mol`, so the force would mix two
        geometries. So is an open shell or a fractional occupation, handed in
        or converged here (`require_closed_shell`): every quantity of the
        chain reads one set of orbitals split at nelectron // 2.
        """
        mol = self.mol0 if mol is None else mol
        if mf is not None and not np.array_equal(
                np.asarray(mf.mol.atom_coords()), np.asarray(mol.atom_coords())):
            raise ValueError(
                'the mean field handed in belongs to another geometry than '
                'the molecule it is evaluated at')
        fresh = False
        if mf is None:
            mf = self.mf0 if mol is self.mol0 else self._mean_fields.get(mol)
            fresh = mf is None
            if fresh:
                # an abandoned mean field is a reference cycle (see
                # `response_kernel`), and numpy-sized garbage never wakes the
                # cyclic collector
                gc.collect()
                with self.phase('t_scf'), \
                        frozen_pair_layout(self.scf_layout()), \
                        frozen_span(self.span_basis), \
                        frozen_frames(self.scf_frames):
                    mf = self.environment.mean_field(
                        mol, converged_factory(self.scf_factory,
                                               self.scf_numerics),
                        self.scf_numerics)
                if self.span_basis is not None and not (
                        getattr(mf, 'span', None) or {}).get('frozen'):
                    # the factory's SCF cut the basis by itself (or not at
                    # all): solved again in the reference's span, so the
                    # walk keeps one orbital space
                    with self.phase('t_scf'):
                        mf = held_in_span(
                            mf, self.span_basis,
                            getattr(self.mf0, 'span', None) or {})
                mf = self.held_count(mf)
                self._mean_fields.put(mol, mf)
        else:
            mf = self.held_count(mf, handed=True)
        # Rank 0's orbitals on every rank: the chain forms X_mo = X_ao C and
        # contracts the kernels' adjoints with this mean field's coefficients,
        # and another rank's SCF can differ from rank 0's by the phases and
        # degenerate rotations of its orbitals. A mean field the ranks
        # converged together arrives locked and this rewrites the same bits;
        # one each rank converged alone does not.
        lockstep_mean_field(mf)
        if getattr(mf, 'mo_coeff', None) is not None:
            require_closed_shell(mf, type(self).__name__, mol)
        if fresh and not getattr(mf, 'converged', True):
            # an SCF this chain ran that stopped short -- not converged, and
            # its |F_ia| above what it was asked for -- is a numerical event:
            # warned about and flagged, and the run carries on. One flagged
            # unconverged on its energy alone (a Kohn-Sham quadrature's noise
            # against a tight conv_tol) with its orbitals converged is neither.
            self.flag_scf_quality(mf, 'the SCF at this geometry stopped short')
        elif fresh:
            self.residual_of(mf)
        return mol, mf

    def held_count(self, mf, handed=False):
        """`mf` with the reference's count of orbitals: as it is where the
        counts agree; else solved again, from its own density, in the span
        the reference holds (`held_in_span`; the full basis for a reference
        that kept every direction), whatever built it -- this chain's
        factory, or a mean field handed in (a state model's, converged in
        its own field). pyscf drops the overlap directions below its
        threshold inside every SCF, and where an eigenvalue crosses it
        between two geometries the count would change inside one chain; the
        frozen conventions and the followed state read one count.

        Warned about and flagged 'orbital_count_changed' wherever it acts.
        `handed`: the mean field was handed in, and its builder's own energy
        (a state model's reference) stays that of its cut basis, while this
        chain's excitation and force stand on the held one; the message
        says so. The two differ by the directions below the cut.
        """
        n0 = int(np.shape(self.mf0.mo_coeff)[-1])
        n = int(np.shape(mf.mo_coeff)[-1])
        if n == n0:
            return mf
        basis = self.span_basis
        if basis is None:
            basis = np.eye(mf.mol.nao_nr())
        if basis.shape[1] != n0:
            return mf
        flag('orbital_count_changed',
             f'the mean field at this geometry carries {n} orbitals and the '
             f'chain\'s reference {n0}: its SCF cut another number of '
             f'overlap directions here. It is solved again in the '
             f'reference\'s {n0}.' + (
                 ' It was handed in: the energy its builder reports (a state '
                 'model\'s reference) stays that of its own cut basis, while '
                 'the excitation and the force stand on the held one; the two '
                 'differ by the directions below the cut.' if handed else ''),
             RuntimeWarning, stacklevel=3)
        with self.phase('t_scf'):
            return held_in_span(mf, basis,
                                getattr(self.mf0, 'span', None) or {})

    def release_displaced(self):
        """Drop what this chain holds of geometries other than its reference:
        the mean fields of the last geometries evaluated (`mean_field`) and
        their |F_ia|. A walk asks a geometry again and keeps them; a finite
        difference never does, and calls this between its points, so each
        point is built beside the reference alone and none carries the last
        one's SCF with its factors. A geometry asked again afterwards is
        solved again."""
        self._mean_fields.clear()
        self._mean_fields.put(self.mol0, self.mf0)
        self._scf_residuals = [(held, r) for held, r in self._scf_residuals
                               if held() is self.mf0]
        # an abandoned mean field is a reference cycle (`mean_field`)
        gc.collect()

    def residual_of(self, mf):
        """max |F_ia| of `mf` (`check_scf_quality`), measured once per mean
        field."""
        for held, resid in self._scf_residuals:
            if held() is mf:
                return resid
        resid = check_scf_quality(mf, self.nocc)
        # the last few by number, the collected ones counted: the measurement
        # is made on every rank together, and collection is not
        self._scf_residuals = ([(weakref.ref(mf), resid)] + self._scf_residuals
                               )[:EVALUATION_CACHE_SIZE + 1]
        return resid

    def flag_scf_quality(self, mf, where):
        """Warn about, and flag in `scf_flags`, a mean field whose |F_ia|
        exceeds `scf_force_tol`, once per entry `where` and mean field
        (`scf_quality_flags`). Returns the residual."""
        resid = self.residual_of(mf)
        # a chain rebuilt from a record, or a copy, may not have the list
        scf_quality_flags(self.__dict__.setdefault('scf_flags', []), mf, resid,
                          where, stacklevel=4)
        return resid

    def require_scf_quality(self, mf, where='force'):
        """The flags (`scf_flags`) a force or coupling `where` on `mf`
        carries: one when its |F_ia| exceeds `scf_force_tol`, warned about,
        none otherwise (`scf_quality_flags`)."""
        require_run(mf, where)
        require_closed_shell(mf, where)
        return scf_quality_flags(self.__dict__.setdefault('scf_flags', []), mf,
                                 self.residual_of(mf), where, stacklevel=4)

    def scf_layout(self):
        """The AO-pair columns the reference mean field's ISDF-K fit kept,
        which the mean field at every other geometry of this chain fits on,
        so that E_0 and its force stay one function along a walk; None for a
        mean field without an ISDF-K fit. A `refreeze` takes its own at the
        new reference, as it does every other convention; from a refreeze
        loop's pass 2 it holds this one (`held_scf_fit`)."""
        if 'layout' not in self._scf_layout:
            self._scf_layout['layout'] = scf_pair_layout(self.mf0)
        return self._scf_layout['layout']

    def hold_scf_layout(self, layout):
        """Hold `layout` as the reference mean field's pair layout (a record
        read back), so `scf_layout` returns it without a new SCF."""
        self._scf_layout = {'layout': layout}


def converged_factory(scf_factory, numerics):
    """`scf_factory` completed by the chain when it returns a mean field that
    has been built but not run, on the run's `numerics`.

    The completion is `distributed_mean_field`: inside a `distributed`
    context every rank runs pyscf's SCF driver against the reduced J/K and
    quadrature, each contributing its block of the auxiliary index and of the
    xc grid, and rank 0's spectrum and orbitals end on all of them. Outside
    one it is `mf.kernel()` with the scaled DIIS (`scaled_diis`). Inside one
    the mean field must use pyscf's own DF (the split is over the rows of
    `cderi`); `distributed_mean_field` refuses any other. The settings of the
    run that act on the SCF (the layout's shared eigensolves) are read off
    `numerics`. An ISDF-K mean field converged here is checked against
    density-fitted exchange at its own density as the serial factory checks
    its own (`isdf_exchange_guard.guard_exchange`).
    """
    numerics = required_numerics(numerics, 'converged_factory')

    def build(mol):
        # no SCF of the chain drops overlap directions by pyscf's own rule
        mf = keep_every_direction(scf_factory(mol))
        if getattr(mf, 'mo_coeff', None) is None:
            distributed_mean_field(mf, numerics=numerics)
            history = getattr(mf, 'callback', None)
            # how it ended, as the serial factory reports its own SCF: a floor
            # stop, or out of cycles (before, an SCF out of cycles over the
            # ranks went on unflagged)
            report_scf_outcome(mf, history if isinstance(history, SCFHistory)
                               else None, 'the run\'s SCF over the ranks')
            # the exchange guard the serial factory runs after its own SCF
            # (`isdf_exchange_guard`), on the SCF the ranks converged
            record = guard_exchange(
                mf, first_dm=getattr(history, 'first_dm', None))
            if isinstance(history, SCFHistory):
                history.isdf_exchange = record
        return mf

    return build


def require_run(mf, where):
    """Refuse a mean field that was never run (no mo_coeff): an input that
    cannot work."""
    if getattr(mf, 'mo_coeff', None) is None:
        raise ValueError(
            f'{where}: the mean field handed in was never run (no '
            f'mo_coeff)')


def scf_quality_flags(flags, mf, residual, where, once=False, stacklevel=3):
    """The one policy on a mean field a force or coupling is taken on: its
    |F_ia| (`residual`) above `scf_force_tol` is warned about and appended to
    `flags` -- {'where', 'residual', 'tol', 'coords'} -- once per entry
    `where`, residual and geometry (once=True: once at all, the first entry
    standing for every later one); the run carries on. The Lagrangian
    assumes the block vanishes, so what is left rides, amplified, in the
    force. Returns copies of the flags this entry carries (once=True:
    every flag held)."""
    tol = scf_force_tol(mf)
    coords = np.array(mf.mol.atom_coords(), float)

    def this_entry(f):
        return (f['where'] == where and f['residual'] == float(residual)
                and np.array_equal(f['coords'], coords))
    if residual > tol and not (flags if once else any(map(this_entry, flags))):
        flags.append({'where': where, 'residual': float(residual),
                      'tol': float(tol), 'coords': coords})
        flag('scf_force_residual',
            f'{where}: the mean field carries |F_ia| = {residual:.2e}, above '
            f'the {tol:.0e} a force on it may carry (`scf_force_tol`); '
            f'the gradient Lagrangian assumes the block vanishes',
            RuntimeWarning, stacklevel=stacklevel)
    return [dict(f) for f in flags if once or this_entry(f)]


def scf_force_tol(mf):
    """The |F_ia| a force on `mf` may carry: what its SCF was converged to
    (pyscf's conv_tol_grad bounds twice the largest |F_ia|), never tighter
    than SCF_GRAD_TOL -- the exchange-correlation quadrature alone leaves
    1e-11 -- and never looser than SCF_OPTIMIZATION_GRAD_TOL, the loosest SCF
    a force is taken on."""
    declared = getattr(mf, 'conv_tol_grad', None)
    declared = (SCF_OPTIMIZATION_GRAD_TOL if declared is None
                else min(float(declared), SCF_OPTIMIZATION_GRAD_TOL))
    return max(declared, SCF_GRAD_TOL)


def check_scf_quality(mf, nocc):
    """max |F_ia| in the MO basis -- the quantity `conv_tol_grad` controls.

    A measurement, not a verdict. The Lagrangian assumes this block vanishes,
    what is left is amplified in the force, and symmetry hides it: a symmetric
    molecule looks converged and is wrong in the fourth digit. So every force,
    coupling and relaxed density warns about, and flags, a mean field above
    `scf_force_tol` (`require_scf_quality`, `scf_flags`; converge to
    SCF_DIFFERENTIABLE_GRAD_TOL),
    while an energy, second order in F_ia, reads it as it is. Under ranks the
    Fock matrix is the distributed SCF's own (`distributed_fock`).
    """
    c = mf.mo_coeff
    with distributed_fock(mf, build=False):
        fock = mf.get_fock()
    return float(np.abs((c.T @ fock @ c)[:nocc, nocc:]).max())
