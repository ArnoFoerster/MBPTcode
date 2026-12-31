"""The electronic-structure side of state-specific solvation: state models.

A state model answers one question, with no knowledge of what produced the
field:

    result = state(h, e)

h an AO one-electron operator added to the core Hamiltonian, e a constant;
result.energy the state's energy in H_vac + h + e and result.dm_eff its
orbital-relaxed density dE/dh (AO, spin-summed), so that the medium's charges
equilibrate with the density the energy actually responds through. A model
warm-starts each call from its previous one. src.environments.solvation_loop iterates
state models against any src.environments.reaction_field medium; a new method joins
by implementing this call (src.gradients.adc.ee_state_model for
ADC(2)).

    HFState    the mean field in the field (the SCF re-converged): Hartree-Fock,
               or a Kohn-Sham reference (its force `isdf_mean_field.
               mean_field_skeleton_force`, the quadrature's motion included)
    MP2State   + DF-MP2 and its relaxed correlation density (Hartree-Fock
               references only: its CPHF answers with the HF kernel)

Both refuse a mean field whose orbital gradient is not converged to
STATE_MODEL_SCF_GRAD_TOL (conv_tol_grad unset or looser): the relaxed density
and the Hellmann-Feynman force assume stationary orbitals. An SCF in the
field that stops short of its tolerances is a numerical event (the policy:
refuse inputs, warn numerics): it is warned about and flagged in
the call's info['flags'] as 'scf_not_converged', and the loop carries on.
HFState's SCF also stops at the floor of its orbital gradient
(`scf_convergence.GradientFloorStop`, not on a mean field with a Newton
finish, which owns its last decades): a loop whose |g| and |dE| have stayed
within SCF_GRAD_FLOOR_FACTOR of their tolerances for SCF_GRAD_FLOOR_CYCLES
cycles without |g| dropping is accepted (converged), warned about and
flagged 'scf_grad_floor' with the |g| it stopped at, and its run in the
mean field's `SCFHistory` carries that |g| as 'grad_floor'.
Each call's info['flags'] is a list of {'flag': name, 'message': text}, the
model's numerical events at that call (src.environments.solvation_loop copies the last
cycle's into its result).

A model whose loop can be resumed (src.environments.solvation_loop, checkpoint)
answers state.checkpoint() -> its warm start as arrays, state.restore(saved)
takes it back, and state.identity() says what it computes (model, basis,
reference, method settings, root), the key a checkpoint is written for.

A mean-field model also answers state.loop_response(h, field): the
response of its density, equilibrated in the medium, contracted with a fixed
operator (src.gradients.scf_loop_response), which the force of a state in
its slow charges reads (src.environments.solvation_loop.force_neq).

A model that can be optimized also answers state.force(h, e) -> (F, info):
its nuclear force in the fixed field with the external operator's own
derivative left out (the medium adds it, src.environments.reaction_field.force), and
info['dm_eff'], info['lr'] = [(weight, transition density)] for its LR terms.
Forces take the dense reference (src.gradients.df_correlation_force) or,
above EE_FORCE_DENSE_MAX_NAO basis functions or when asked (force_route), the
tiled route over the current MPI ranks (df_correlation_force_tiled); an MP2
call's energy and relaxed density come from the same engine and route
(mp2_density / mp2_density_tiled), which also serve a mean field that dropped
linearly dependent AO combinations (nmo < nao).

Over MPI ranks (src.Base.utils.parallel.mpi_grid.current_comm) every rank calls the
model with the same field; every call and force returns rank 0's bits on every
rank (lockstep), the mean field included (lockstep_mean_field), so the loop
above takes one decision on all ranks. The SCF in the field is divided over
the ranks (`distributed_df.distributed_mean_field`: each rank's rows of the
fitted tensor, or its tiles of an ISDF-K grid, and its block of the
quadrature), so no rank holds a whole three-centre tensor; serially that is
the mean field's own `kernel(dm0)`. On every rank count HFState's SCF
extrapolates on the scaled DIIS matrix (`scaled_diis.ScaledCDIIS`), as every
SCF of the code does: started from the previous call's density, its errors are
small from the first cycle, where pyscf's own extrapolation averages the
stored Fock matrices and LAPACK's dsyevr can refuse its graded matrix. The slices depend on the
nuclei alone, not on the field: every HFState of one SCF factory at one
geometry converges on the same ones (built by the first, handed to the
others), and they are released when an HFState of the calculation converges
at other nuclei, so a walk holds one geometry's slices at a time. The dense
reference is replicated on every rank; serially the locksteps are no-ops.
"""
import threading

import numpy as np
from pyscf import lib
from pyscf.dft.rks import KohnShamDFT

from src.Base.factorization.distributed_df import (distributed_mean_field,
                                                  release_distributed,
                                                  share_distributed)
from src.Base.factorization.distributed_isdf_jk import scf_pair_layout
from src.Base.factorization.isdf_jk import (frozen_frames, frozen_pair_layout,
                                            interpolated_exchange,
                                            reference_frames)
from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (EE_FORCE_DENSE_MAX_NAO, EE_RI_TILE_GB,
                                         STATE_MODEL_SCF_GRAD_TOL)
from src.Base.pyscf.scaled_diis import install_scaled_diis
from src.Base.pyscf.scf_convergence import (GradientFloorStop, NewtonFinished,
                                           SCFHistory)
from src.Base.utils.record_io import record_hash
from src.Base.utils.timing import stage
from src.Base.utils.parallel.mpi_grid import (broadcast, current_comm, distributed, lockstep,
                                              lockstep_mean_field)
from src.Base.utils.parallel.threads import blas_single_threaded
from src.gradients import df_correlation_force as dcf
from src.gradients import df_correlation_force_tiled as tcf
from src.gradients.df_factors import mp2_factors
from src.gradients.isdf_mean_field import mean_field_skeleton_force
from src.gradients.orbital_tangents import MOTangents
from src.gradients.solvated_hessian import HeldOperatorResponse
from src.SingleReference.common.df_amplitudes import spin_scaling_factors
from src.gradients.scf_loop_response import (loop_density_response,
                                             scf_in_continuum)


FORCE_ROUTES = ('auto', 'dense', 'tiled')


class StateResult:
    """energy (Hartree), dm_eff (AO, spin-summed), info (model-specific)."""

    def __init__(self, energy, dm_eff, info=None):
        self.energy, self.dm_eff, self.info = float(energy), dm_eff, info or {}


class SurfaceFrames:
    """The conventions an ISDF-K mean field's fit is placed on along one
    surface of state models: the atomic frames and pivoted points
    (`isdf_jk.FrozenFrames`) and the pair layout of the surface's first SCF,
    its reference, which every HFState handed this object places its fit on
    at any other geometry (`isdf_jk.frozen_frames`, `frozen_pair_layout`),
    as a factor chain's reference mean field does
    (`reference_mean_field.ReferenceMeanField`). Re-taken at every geometry,
    the pivots are a discrete choice and the covariant frames turn at 1/gap
    near a degenerate neighbour tensor, so the energy is not one smooth
    function of the nuclei. At the reference the frozen frames are the
    covariant ones bit for bit. Nothing to freeze on a density-fitted mean
    field: `frames` and `layout` stay None."""

    def __init__(self):
        self.captured = False
        self.frames = self.layout = None

    def place(self, mf):
        """Before `mf`'s first SCF: its fit on the surface's frames and
        layout, once the reference has fixed them (`ISDFJK.fit_frames` and
        `fit_layout` keep what the blocks hold, without building)."""
        if not self.captured or not interpolated_exchange(mf):
            return
        with frozen_pair_layout(self.layout), frozen_frames(self.frames):
            mf.with_df.fit_layout()
            mf.with_df.fit_frames()

    def capture(self, mf):
        """After the surface's first SCF: its frames and layout are the
        surface's (and its own force turns its points with them). A first
        SCF already placed on frozen frames -- the surface evaluated inside an
        enclosing `frozen_frames` block, as a finite-difference Hessian's
        stencil -- gives the surface those frames."""
        if self.captured:
            return
        held = (mf.with_df.frozen_frames if interpolated_exchange(mf)
                else None)
        self.frames = held if held is not None else reference_frames(mf)
        self.layout = scf_pair_layout(mf)
        self.captured = True


#: The mean field holding the slices of the geometry an HFState converged at
#: last, per thread (a simulated rank is a thread), and what they were built
#: for (`_geometry_slices`).
_SLICES = threading.local()


def _slices_key(state, comm):
    """What the distributed slices of an HFState's SCF are built for: its
    factory, the communicator, the frames its fit is placed on, and the
    molecule's nuclei, basis, charge and spin (the slices of the J/K fit and
    of the quadrature do not read the field)."""
    mol = state.mol
    frames = None if state.frames is None else state.frames.frames
    return (state.make_scf, comm, frames,
            np.asarray(mol.atom_coords(), float).tobytes(),
            record_hash(mol._basis), int(mol.charge), int(mol.spin))


def _same_key(a, b):
    return (a is not None and b is not None and all(x is y for x, y in
                                                    zip(a[:3], b[:3]))
            and a[3:] == b[3:])


def _geometry_slices(mf, key):
    """Before `mf` converges over the ranks: hand it the slices held for
    `key` (module docstring), or release the ones held for another geometry
    first, so two geometries' slices are never held at once."""
    held = getattr(_SLICES, 'held', None)
    if held is not None and _same_key(held[0], key):
        if held[1] is not mf:
            share_distributed(held[1], mf)
        return
    if held is not None:
        release_distributed(held[1])
        _SLICES.held = None


class HFState:
    """Closed-shell mean field in an external field. make_scf(mol) -> a
    configured, unconverged pyscf RHF or RKS (density fitting, tolerances,
    conv_tol_grad at most STATE_MODEL_SCF_GRAD_TOL) in the gas phase; its core
    Hamiltonian is replaced by h_vac + h on each call. frames: the
    `SurfaceFrames` of the surface this state is a point of (None: an ISDF-K
    fit placed on its own geometry's frames)."""

    def __init__(self, mol, make_scf, frames=None):
        self.mol = mol
        self.make_scf = make_scf
        self.frames = frames
        self.mf = make_scf(mol)
        # the mean field is this model's own: its SCF keeps the scaled DIIS
        install_scaled_diis(self.mf)
        if frames is not None:
            frames.place(self.mf)
        grad = getattr(self.mf, 'conv_tol_grad', None)
        if grad is None or grad > STATE_MODEL_SCF_GRAD_TOL:
            raise ValueError(f'the state model\'s SCF has conv_tol_grad {grad}: set it '
                             f'to {STATE_MODEL_SCF_GRAD_TOL:.0e} or tighter (the relaxed '
                             'density and the force assume stationary orbitals)')
        self._h0 = self.mf.get_hcore()
        self._dm = None
        # the last call's flags
        self.flags = []
        # the floor stop (module docstring); a Newton finish ends the SCF
        # on its own steps instead
        self._floor = None
        if not isinstance(self.mf, NewtonFinished):
            self._floor = GradientFloorStop()
            self.mf.check_convergence = self._floor

    def __call__(self, h, e):
        h1 = self._h0 + h
        self.mf.get_hcore = lambda *a, **k: h1
        if self._floor is not None:
            self._floor.reset()
        comm = current_comm()
        with stage(None, 'loop_scf'):
            if comm is None or comm.Get_size() == 1:
                # BLAS at one thread under pyscf's OpenMP Fock build, as the
                # distributed branch holds it
                with blas_single_threaded():
                    self.mf.kernel(dm0=self._dm)
            else:
                _geometry_slices(self.mf, _slices_key(self, comm))
                distributed_mean_field(self.mf, comm, dm0=self._dm)
        lockstep_mean_field(self.mf)
        if self.frames is not None:
            self.frames.capture(self.mf)
        if comm is not None and comm.Get_size() > 1 and \
                getattr(self.mf, '_distributed', None) is not None:
            # keyed after the capture: at the reference the frames it fixes
            # are the ones these slices were placed on
            _SLICES.held = (_slices_key(self, comm), self.mf)
        # rank 0's mean field, converged flag included, on every rank
        flags = []
        last = self._floor.seen[-1] if self._floor and self._floor.seen else None
        if not self.mf.converged:
            text = 'the SCF in the external field did not converge; kept where it stopped'
            if last is not None:
                text += f' (cycle {last[0]}: |g| {last[2]:.2e}, dE {last[1]:.2e} Ha)'
            flag('scf_not_converged', text, RuntimeWarning, into=flags)
        elif self._floor is not None and self._floor.fired is not None:
            cycle, g, d_e = self._floor.fired
            tol = float(self.mf.conv_tol_grad)
            text = (f'the SCF in the external field stalled at |g| {g:.2e} '
                    f'({g / tol:.1f} x conv_tol_grad {tol:.0e}, dE {d_e:.2e} Ha) '
                    f'for {self._floor.cycles} cycles; accepted at cycle {cycle}')
            flag('scf_grad_floor', text, RuntimeWarning, into=flags)
            history = self.mf.callback
            if isinstance(history, SCFHistory) and history.runs:
                history.runs[-1]['grad_floor'] = g
        self.flags = flags
        self._dm = self.mf.make_rdm1()
        return StateResult(self.mf.e_tot + e, self._dm,
                           {'e_hf': self.mf.e_tot + e, 'flags': flags})

    def force(self, h, e):
        r = self(h, e)
        return lockstep(mean_field_skeleton_force(self.mf)), dict(dm_eff=r.dm_eff, lr=[],
                                                     flags=r.info['flags'])

    def loop_response(self, h, field, numerics):
        """(natm, 3) Tr[h dD/dR] of this mean field equilibrated in `field`
        (its last call the loop's converged cycle): the density's response
        with the continuum's at eps_static (`scf_loop_response`), its
        Z-vector solved on `numerics`, the run's."""
        return lockstep(loop_density_response(self.mf, self._h0,
                                              field.scf_continuum(), h,
                                              numerics))

    def in_continuum(self, mf, field):
        """`mf`, this model's mean field at `field`'s equilibrium or a copy
        of it a chain brought to its own orbital count, as the self-consistent
        field of the continuum itself, the same orbitals
        (`scf_loop_response.scf_in_continuum`): what a quantity that reads the
        equilibrium's orbitals is differentiated on."""
        return scf_in_continuum(mf, self._h0, field.scf_continuum())

    def held_operator_response(self, numerics, what):
        """`solvated_hessian.HeldOperatorResponse` of the mean field of the
        last call."""
        return HeldOperatorResponse(self.mf, MOTangents(
            self.mf, None, numerics, held_operator=True))

    def checkpoint(self):
        """The SCF warm start (module docstring) with the orbitals it is
        tagged with: pyscf builds the first exchange of a tagged density from
        its occupied orbitals, of an untagged one from the density, and the
        two differ in the last bits."""
        if self._dm is None:
            return {'dm': None}
        return {'dm': np.asarray(self._dm), 'mo_coeff': self._dm.mo_coeff,
                'mo_occ': self._dm.mo_occ}

    def identity(self):
        """The reference this model converges (module docstring)."""
        mf, mol = self.mf, self.mol
        df = getattr(mf, 'with_df', None)
        return dict(model='mean field', scf=type(mf).__name__,
                    xc=getattr(mf, 'xc', None) if isinstance(mf, KohnShamDFT) else None,
                    basis=record_hash(mol._basis), charge=int(mol.charge),
                    spin=int(mol.spin),
                    jk_auxbasis=None if df is None else str(getattr(df, 'auxbasis', None)))

    def restore(self, saved):
        dm = saved.get('dm')
        self._dm = None if dm is None else lib.tag_array(
            np.array(dm, float), mo_coeff=np.array(saved['mo_coeff'], float),
            mo_occ=np.array(saved['mo_occ'], float))


class MP2State:
    """MP2 (density-fitted, `auxbasis`, `frozen` core orbitals) on an HFState.
    numerics: the one `Numerics` of the calculation, required (the Z-vector's
    tolerances, scf; the RI tiles, layout.tile_gb, None: EE_RI_TILE_GB; and an
    ADC2State's solve on this model, adc); force_route, max_memory (MB, default
    mol.max_memory): the force's route (tiled_force_route) and the tiled
    route's memory bound; factors: the tiled route's factor provider
    (`df_correlation_force_tiled.mp2_force_tiled`), by default the fit's own
    RI factors (`df_factors.mp2_factors`); spin_scaling: None (MP2), 'scs', 'sos'
    (ADC2_SPIN_SCALING) or (c_os, c_ss): SCS-MP2, the ground state of an
    ADC2State on this model, which is then SCS-ADC(2) with the same factors."""

    def __init__(self, hf, frozen=0, auxbasis=None, force_route='auto',
                 max_memory=None, numerics=None, factors=None, spin_scaling=None):
        if numerics is None:
            raise ValueError('MP2State needs its Numerics (the Z-vector\'s tolerances, '
                             'the RI tiles, the ADC solve of a state on it): there are '
                             'no defaults to fall back on')
        if isinstance(hf.mf, KohnShamDFT):
            raise ValueError('MP2State needs a Hartree-Fock reference: its relaxed '
                             'density and force solve the CPHF with the HF kernel, '
                             f'not {type(hf.mf).__name__}\'s')
        # its force differentiates a density-fitted reference: none, or an
        # interpolated (ISDF-K) one, is refused here, before any solve
        dcf.jk_fit(hf.mf)
        self.hf, self.frozen, self.auxbasis = hf, frozen, auxbasis
        self.mol = hf.mol
        tiled_force_route(force_route, self.mol)
        tile_gb = numerics.layout.tile_gb
        self.tile_gb = EE_RI_TILE_GB if tile_gb is None else tile_gb
        self.force_route, self.max_memory = force_route, max_memory
        self.numerics = numerics
        self.factors = mp2_factors if factors is None else factors
        self.spin_scaling = spin_scaling
        self.scaling = spin_scaling_factors(spin_scaling)
        # the relaxed density of the last call: the loop response reads it
        self._last_dm = None

    @property
    def mf(self):
        return self.hf.mf

    def __call__(self, h, e):
        r = self.hf(h, e)
        flags = list(r.info['flags'])
        e2, D2 = lockstep(self._relaxed(flags))
        flags = broadcast(flags, current_comm())
        self._last_dm = r.dm_eff + D2
        return StateResult(r.energy + e2, r.dm_eff + D2,
                           dict(r.info, e_mp2=e2, flags=flags))

    def loop_response(self, h, field, numerics):
        """Tr[h dD_0/dR] (natm, 3) of this MP2 ground state's equilibrium loop
        in `field`, the last call its converged cycle: what the force of
        G_neq(X | S0) reads (`solvation_loop.force_neq`). MP2's relaxed
        density has no analytic nuclear response here, so it is the
        five-point lambda difference of the loop's force
        (`solvation_loop.loop_response_by_difference`) on fresh models of this
        one at these nuclei, each warm-started from this model's SCF: four
        loops and four MP2 forces."""
        from src.environments import solvation_loop as sl
        if self._last_dm is None:
            raise ValueError('the loop response is read on the converged loop: call '
                             'this model in its loop first')

        def fresh():
            moved = MP2State(HFState(self.mol, self.hf.make_scf, frames=self.hf.frames),
                             self.frozen, self.auxbasis, self.force_route, self.max_memory,
                             self.numerics, self.factors, self.spin_scaling)
            moved.restore(self.checkpoint())
            return moved
        return sl.loop_response_by_difference(fresh, h, field, self._last_dm, numerics)

    def _relaxed(self, flags):
        """(e_mp2, D): D the orbital-relaxed correlation density (AO,
        spin-summed, the SCF part removed), d E_MP2 / d h, from the force's
        own engine (no derivative integrals): the tiled route over the ranks or
        the dense reference, as force_route decides; a short Z-vector solve
        flagged into flags."""
        mf, mol = self.hf.mf, self.mol
        if tiled_force_route(self.force_route, mol):
            comm, _ = tcf.prepare(mf, mol, self.frozen, self.auxbasis, False,
                                  self.tile_gb, max_memory=self.max_memory)
            provider = self.factors(mol, mf, self.frozen, self.auxbasis, self.tile_gb,
                                    comm, None)
            e2, gam = tcf.mp2_density_tiled(mf, mol, provider, self.frozen,
                                            self.auxbasis, self.numerics, flags,
                                            self.scaling)
        else:
            with distributed(None):   # the dense reference: serial, on every rank
                e2, gam = dcf.mp2_density(mf, mol, self.frozen, self.auxbasis,
                                          self.numerics, flags, self.scaling)
        C = np.asarray(mf.mo_coeff)
        return float(e2), C @ gam @ C.T

    def checkpoint(self):
        return self.hf.checkpoint()

    def identity(self):
        out = dict(self.hf.identity(), model='MP2', frozen=self.frozen,
                   auxbasis=str(self.auxbasis))
        if self.scaling is not None:
            out['spin_scaling'] = list(self.scaling)
        return out

    def restore(self, saved):
        self.hf.restore(saved)

    def force(self, h, e):
        flags = list(self.hf(h, e).info['flags'])
        mf, mol = self.hf.mf, self.mol
        if tiled_force_route(self.force_route, mol):
            F, (_, gam, _, _) = tcf.mp2_force_tiled(mf, mol, self.factors, self.frozen,
                                                    self.auxbasis,
                                                    tile_gb=self.tile_gb,
                                                    max_memory=self.max_memory,
                                                    numerics=self.numerics, flags=flags,
                                                    scaling=self.scaling)
        else:
            with distributed(None):   # the dense reference: serial, on every rank
                F, (_, gam, _, _) = dcf.mp2_force(mf, mol, self.frozen, self.auxbasis,
                                                  numerics=self.numerics, flags=flags,
                                                  scaling=self.scaling)
        C = np.asarray(mf.mo_coeff)
        F, info = lockstep((F, dict(dm_eff=mf.make_rdm1() + C @ gam @ C.T, lr=[])))
        return F, dict(info, flags=broadcast(flags, current_comm()))


def tiled_force_route(route, mol):
    """True when a correlated state model's force takes the tiled route:
    route 'tiled', or 'auto' above EE_FORCE_DENSE_MAX_NAO basis functions."""
    if route not in FORCE_ROUTES:
        raise ValueError(f'force_route={route!r}; expected one of {FORCE_ROUTES}')
    return route == 'tiled' or (route == 'auto' and mol.nao > EE_FORCE_DENSE_MAX_NAO)
