"""The cubic nuclear gradient of the dRPA ground state on the space-time/ISDF
factorization.

    E_c = (1/2pi) int dw Tr[ ln(1 - chi0(iw)) + chi0(iw) ],   chi0 from proj(tau)

is a closed-form functional of (eps, X_mo, D): in the quasi-boson language it
is variational in the RPA amplitudes, so no amplitude multiplier exists and
the only response is the mean field's, which the orbital Lagrangian carries.
`space_time_adjoint.rpa_energy_and_adjoint` supplies E_c and its adjoints at
the forward pass's own cost; `FactorChain.nuclear_gradient` puts them on the
nuclei. The mean-field gradient is added here and never inside the chain:

    E(R) = E_HF(R) + E_c(R),      dE/dR = dE_HF/dR + dE_c/dR.

The imaginary-time grid and the frequency quadrature are fixed parameters of
the surface, chosen once for the reference gap and range.

On sliced factors (`sliced=True`, over more than one rank) the energy and its
adjoint gather X_mo and D once for their sweeps and the nuclear assembly X_mo
once more, so between geometries a rank holds its grid rows alone, and the
layout adds no difference: on one mean field, and on a pyscf that repeats its
bits, the force is the whole layout's bit for bit. pyscf's threaded K builds
and mean-field force do not repeat their bits from run to run, so two
evaluations are compared on an anchored bar. On the row fit (`fit='rows'`) the
rows are the fit's own and no rank forms the fit whole; the force is then
the derivative of that fit's estimator (`FrozenFactorization`).
"""
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.Base.numerical_flags import collecting, flag, gathered
from src.gradients.isdf_second_derivative import ranks_share_mean_field_columns
from src.gradients.reference_mean_field import recorded_scf_fit
from src.gradients.rpa.chain_hessian import ChainHessian, direction_columns
from src.gradients.rpa.chain_settings import CarriedGrids, chain_setting, rpa_counts
from src.gradients.rpa.df_chi0_tangent import DRPATarget
from src.Base.declaration import SurfacePhysics
from src.environments.environment import environment_label
from src.Base.utils.grids.grids import gap_scaled_w0, gauss_legendre_grid
from src.Base.utils.grids.time_frequency import (TimeFrequencyGrid,
                                                 minimax_points_for_accuracy)
from src.Base.orbital_spaces import get_occ_virt_indices
from src.Base.utils.parallel.mpi_grid import lockstep
from src.SingleReference.LinearResponse.rpa_energy import (
    declared_ground_state, ground_state_energy)
from src.SingleReference.LinearResponse.solvated_rpa_energy import fold_terms
from src.Base.pyscf.dispersion import refuse_dispersion_under_rpa
from src.Base.geometry.geometry import molecule_at
from src.gradients.rpa.factor_chain import (FactorChain, FrozenFactorization,
                                            OrbitalCapture)
from src.gradients.mean_field_response import (SummedMultiplier,
                                               relaxed_multiplier)
from src.gradients.rpa.exchange_double_counting import (
    double_counting_force, exx_double_counting_skeleton, exx_double_counting_Y,
    reference_skeleton_force, reference_skeleton_refusal)
from src.gradients.rpa.solvated_energy import fold_bar_to_gauge
from src.gradients.rpa.space_time_adjoint import rpa_energy_and_adjoint
from src.gradients.surface import PotentialEnergySurface


@dataclass
class GroundAdjoints:
    """E_c^dRPA's adjoints at one geometry, the inputs of its nuclear
    assembly (`RPAGroundStateChain.correlation_adjoints`): on the orbital
    energies, the factors X_mo and D, the double-counting term's
    orbital-rotation gradient, the fold's bars on the dressed metric, and
    what they were taken on (the mean field, the environment of the
    dressed gauge, the auxiliary molecule, grid and X_mo of the
    factorization), and the multiplier a relaxed density of E_c solved on
    that mean field, if one did."""
    mf: Any
    e_c: float
    eps_bar: Any
    x_bar: Any
    d_bar: Any
    y_extra: Any
    root_bar: Any
    kernel_bar: Any
    environment: Any
    auxmol: Any
    crd: Any
    x_mo: Any
    #: The multiplier a relaxed density of E_c solved on `mf`
    #: (`correlation_density`), or None.
    multiplier: Any = None


class RPAGroundStateChain(ChainHessian, FactorChain, PotentialEnergySurface):
    """E_HF + E_c^dRPA and its nuclear gradient on a frozen factorization and quadrature.

    Under ranks (`with distributed(comm):`) every rank runs the chain whole
    and `rpa_energy_and_adjoint` divides its frequency loop over them.

    AN ABSOLUTE TOTAL ENERGY IN A CONTINUUM IS NOT TRUSTWORTHY under the
    default interaction. The exact block fold of the ACFDT log-determinant
    keeps the BARE interaction in the linear counter-term while the default
    here dresses it, and the dressing throws away the leading solute-solvent
    dispersion term -- enough to leave water DESTABILIZED by toluene.
    Excitation energies, quasiparticle levels and any difference taken at a
    FIXED geometry are free of it, as is every gas-phase total energy.
    `fold=True` restores it (the solvated dRPA energy of
    `src/SingleReference/LinearResponse/solvated_rpa_energy.py`, whose
    gradient is `gradients.rpa.solvated_energy`), on the cavity the caller
    gives: on the
    electrostatic one the term is several times too large, and it belongs on
    the solvent-accessible surface.

    In an EQUILIBRIUM continuum E_0 and its force are those of the
    non-equilibrium one bit for bit (`environment_at`): the ground state
    relaxes in eps_static in both modes, and the equilibrium switch moves only
    an excitation's response.
    """

    #: The ingredients this surface provides (`surface.INGREDIENT_DOCS`).
    INGREDIENTS = frozenset({'energy', 'hessian', 'mean_field', 'phase',
                             'physics', 'scf_flags', 'to_record'})

    READS_SLICED_FACTORS = True

    # the working-set cap of the tiled intermediates, and whether the energy
    # folds the continuum's frequency dependence: choices of `settings`
    tile_gb = chain_setting('layout.tile_gb')
    fold = chain_setting('solvent.fold')

    def __init__(self, mol, scf_factory, numerics=None, mf=None,
                 environment=None, factorization=None, carried=None):
        super().__init__(mol, scf_factory, numerics=numerics, mf=mf,
                         environment=environment, factorization=factorization)
        # the quadrature: the one a chain before this resolved (`carried`),
        # else its own where derived, else the excited state's
        ntau, nfreq = rpa_counts(self.settings, carried)
        refuse_dispersion_under_rpa(self.mf0, type(self).__name__)
        eps = np.asarray(self.mf0.mo_energy, float)
        occ, virt = get_occ_virt_indices(eps, self.nocc)
        self.gap = eps[virt].min() - eps[occ].max()
        e_max = eps[virt].max() - eps[occ].min()
        # the tau count follows the Laplace test error of the reference range
        self.ntau = (minimax_points_for_accuracy(
            self.gap, e_max, target=self.settings.quadrature.tau_target)[0]
                     if ntau is None else int(ntau))
        # the frequency axis is the quadrature of the energy integral itself
        nu, wt = gauss_legendre_grid(nfreq, w0=gap_scaled_w0(eps, self.nocc))
        self.grid = TimeFrequencyGrid.minimax_split(
            self.ntau, self.gap, e_max, nu, wt, with_sine=False,
            with_inverse=False)

    def _tile_kw(self):
        return {} if self.tile_gb is None else {'tile_gb': self.tile_gb}

    def environment_at(self, mol):
        """The screening E_c reads at THIS geometry: the solvent's electronic
        response, in either solvation mode.

        E_c is the zero-point energy of the solute's density fluctuations, and
        only the solvent's electrons follow them -- with eps_inf and its pole
        g(iw) (Duchemin, Amblard and Blase, J. Chem. Theory Comput. 20, 9072
        (2024)). The slow orientational polarization follows the mean density,
        which the mean field already carries at eps_static, and in equilibrium
        it relaxes around the excitation's density difference, which only the
        excitation carries. So an equilibrium continuum is read through its
        non-equilibrium partner: E_0 and its force are one function in both
        modes, while the declared environment (and its mean field) stays the
        one given. eps_static inside E_c would be a different functional.
        """
        return correlation_screening(super().environment_at(mol))

    def _fold_terms(self, mol, auxmol):
        """(screening, counter_term) of the frequency-dependent fold, or
        (None, None) for the interaction this surface uses by default.

        The fold is v + g(iw) vtilde inside the logarithm with the BARE
        interaction in the linear counter-term, which is what an exact block
        fold of the log-determinant over a non-overlapping solvent keeps. The
        two are ONE choice and `fold_terms` makes it in one place for every
        chain that folds.

        It is off unless asked for, because the dispersion term it restores
        belongs on the solvent-accessible surface and not on the electrostatic
        cavity, where it is several times too large.
        """
        if not self.fold:
            return None, None
        return fold_terms(self.environment_at(mol), auxmol,
                          self.grid.omega_points)

    def _forward(self, mol, mf, want_grad):
        """E_c (and its adjoints) on the factors at `mol`, plus the reverse pass's inputs."""
        x_mo, d, eps, auxmol, crd, _ = self.factors_at(mol, mf)
        screening, counter_term = self._fold_terms(mol, auxmol)
        with self.phase('t_rpa_backward' if want_grad else 't_rpa'):
            out = rpa_energy_and_adjoint(x_mo, d, eps, self.nocc, self.grid,
                                         want_grad=want_grad,
                                         screening=screening,
                                         counter_term=counter_term,
                                         **self._tile_kw())
        return out, (auxmol, crd, x_mo)

    def correlation_energy(self, mol=None, mf=None):
        """E_c^dRPA in Hartree."""
        mol, mf = self.mean_field(mol, mf)
        return float(self._forward(mol, mf, False)[0])

    @property
    def physics_ground_state(self):
        """E_0 = E_HF + E_c^dRPA, on whatever functional the mean field is."""
        return declared_ground_state(self.mf0, 'rpa')

    @property
    def physics(self):
        """What this chain computes: E_0 alone, with no state on it.

        Declared by the chain, not stamped on it from outside, so a surface
        built directly carries the same declaration as one dispatched.
        """
        return SurfacePhysics(self.physics_ground_state, None,
                              environment_label(self.environment))

    def ground_state(self, mol=None, mf=None):
        """E_0 with its terms, through the one production assembly."""
        mol, mf = self.mean_field(mol, mf)
        e_c = float(self._forward(mol, mf, False)[0])
        return ground_state_energy(declared_ground_state(mf, 'rpa'), mf, mol,
                                   e_corr=e_c)

    def energy(self, mol=None, mf=None):
        """(E, E_HF, E_c) in Hartree, E = E_HF + E_c."""
        e0 = self.ground_state(mol, mf)
        # the double-counting term is stored as E_HF - E_ref, so the two
        # recover E_HF[rho] exactly rather than to a rounding
        e_hf = e0.terms['E_ref'] + e0.terms['E_x^HF - E_xc']
        return e0.total, e_hf, e0.terms['E_c^dRPA']

    def correction(self, mol=None, mf=None):
        """(F, E_c) in Hartree: F = E_0 - E_ref = E_c^dRPA + E_x^exact - E_xc
        on the orbitals of `mf`, what the dRPA ground state adds to the mean
        field's own energy. Charges held in the core Hamiltonian reach it
        through the orbitals alone: their energy is in both members."""
        terms = self.ground_state(mol, mf).terms
        return terms['E_x^HF - E_xc'] + terms['E_c^dRPA'], terms['E_c^dRPA']

    def correction_gradient(self, mol, mf, responding=None, adjoints=None):
        """(dF/dR, diagnostics) of F (`correction`) on `mf`:
        `correlation_gradient` with the double-counting skeleton left to the
        fit adjoint of its own assembly (`double_counting_force`).

        responding: a function of the mean field on this chain's orbital
        count that gives the same orbitals as the self-consistent field they
        follow the nuclei in, whose response kernel and Fock derivative the
        multiplier and the skeleton take. None: that mean field itself, any
        charges in its core Hamiltonian held fixed and their own derivative
        left to the caller. The continuum's
        (`state_models.HFState.in_continuum`): F with its charges following
        the density. adjoints: the `correlation_adjoints` where the caller
        has them."""
        mol, mf = self.mean_field(mol, mf)
        a = self.correlation_adjoints(mol, mf) if adjoints is None else adjoints
        responding = mf if responding is None else responding(mf)
        with self.one_fit_adjoint(responding):
            with self.phase('ground_exx_skeleton'):
                g_extra = double_counting_force(responding)
            with self.phase('ground_assembly'):
                return self.nuclear_gradient(
                    mol, responding, a.auxmol, a.crd, a.x_mo, a.eps_bar,
                    a.x_bar, a.d_bar, y_extra=a.y_extra, g_extra=g_extra,
                    root_bar=a.root_bar, kernel_bar=a.kernel_bar)

    def correction_response(self, mol, mf):
        """(dF/dR, D) of F (`correction`) on `mf`, the charges in its core
        Hamiltonian held fixed: `correction_gradient`, and D = dF/dh in the AO
        basis, `correlation_density`'s, off one reverse pass and one multiplier
        solve. The charges' own derivative, Tr[D dh/dR], is the caller's."""
        mol, mf = self.mean_field(mol, mf)
        a = self.correlation_adjoints(mol, mf)
        capture = OrbitalCapture(density_only=True)
        self._orbital_capture = capture
        try:
            self.nuclear_gradient(mol, mf, a.auxmol, a.crd, a.x_mo, a.eps_bar,
                                  a.x_bar, a.d_bar, y_extra=a.y_extra)
        finally:
            self._orbital_capture = None
        density, solved = self._relaxed_density(mf, capture)
        # the same right-hand side, built again: judged by its residual
        self._held_multiplier = SummedMultiplier((solved,), self.nocc)
        try:
            grad, _ = self.correction_gradient(mol, mf, adjoints=a)
        finally:
            self._held_multiplier = None
        return grad, density

    def correlation_gradient(self, mol=None, mf=None):
        """(dE_c/dR, E_c, diagnostics). Nothing larger than three-index."""
        mol, mf = self.mean_field(mol, mf)
        a = self.correlation_adjoints(mol, mf)
        if getattr(getattr(self, '_orbital_capture', None), 'density_only',
                   False):
            # a relaxed density reads the orbital response alone: the
            # skeleton (four-centre derivative exchange) is the force's
            y_extra, g_extra = a.y_extra, None
        else:
            with self.phase('ground_exx_skeleton'):
                y_extra, g_extra = self.kohn_sham_gradient_correction(mol, mf)
        with self.phase('ground_assembly'):
            grad, diags = self.nuclear_gradient(
                mol, mf, a.auxmol, a.crd, a.x_mo, a.eps_bar, a.x_bar, a.d_bar,
                y_extra=y_extra, g_extra=g_extra,
                root_bar=a.root_bar, kernel_bar=a.kernel_bar)
        return grad, a.e_c, dict(diags, e_c=a.e_c)

    def correlation_adjoints(self, mol, mf):
        """The `GroundAdjoints` of E_c^dRPA at (mol, mf): everything
        `correlation_gradient` hands its nuclear assembly but the
        double-counting skeleton. They are linear inputs of that assembly,
        so another target's assembly on the same factorization and mean
        field may carry them (`ExcitedStateChain.excitation_gradient(
        riding=)`), one multiplier solve and one fit adjoint for both.

        THE EXACT-EXCHANGE / DOUBLE-COUNTING TERM RIDES ALONG. E_0 is
        E_HF + E_c^dRPA whatever the starting point, so on a Kohn-Sham
        reference the surface carries E_x^exact - E_xc as well. Its Y joins
        the Lagrangian BEFORE the multiplier solve because it shares Lambda
        (`y_extra`); its skeleton is the caller's (`correlation_gradient`, or
        `reference_force`, which takes it together with the mean field's).
        On Hartree-Fock both are identically zero.

        THE FOLD'S OWN ADJOINTS. N = R^-1 vtilde R^-1 is not a function of
        the factors, so its adjoint leaves the frequency loop separately and
        lands on the dressed metric: on the root R, which D reads too, and on
        vtilde, which it does not (`root_bar`, `kernel_bar`, None unless the
        fold is active)."""
        self.require_differentiable_environment()
        self.flag_scf_quality(mf, 'correlation_gradient')
        with self.phase('ground_forward'):
            (e_c, eps_bar, x_bar, d_bar, fold_bar), (auxmol, crd, x_mo) = (
                self._forward(mol, mf, True))
        environment = self.environment_at(mol)
        root_bar, kernel_bar = fold_bar_to_gauge(auxmol, environment,
                                                 fold_bar)
        held = getattr(self, '_density_multiplier', None)
        return GroundAdjoints(
            multiplier=held if held is not None and held.mf is mf else None,
            mf=mf, e_c=float(e_c), eps_bar=eps_bar, x_bar=x_bar, d_bar=d_bar,
            y_extra=exx_double_counting_Y(mf, self.nocc), root_bar=root_bar,
            kernel_bar=kernel_bar, environment=environment, auxmol=auxmol,
            crd=crd, x_mo=x_mo)

    def reference_force(self, mf):
        """d E_HF[D]/dR at fixed coefficients, D this mean field's density:
        the part of dE_0/dR outside the Lagrangian, which `total_gradient`
        takes as `mean_field_gradient(mf)` plus the double-counting skeleton
        (`exx_double_counting_skeleton`, skel(HF) - skel(KS)). The KS members
        cancel, so on a mean field the collapse covers
        (`exchange_double_counting.reference_skeleton_refusal`) it is ONE
        Hartree-Fock skeleton on the Kohn-Sham orbitals, with no xc grid term
        at all; elsewhere the two of today. Rank 0's on every rank."""
        self.require_scf_quality(mf, 'mean_field_gradient')
        if reference_skeleton_refusal(mf) is None:
            return np.asarray(reference_skeleton_force(mf, numerics=self.settings))
        return (self.mean_field_gradient(mf)
                + exx_double_counting_skeleton(mf, mf.mol))

    def hessian_target(self, mol, mf):
        """E_c^dRPA as a target of the chain's Hessian (`chain_hessian`)."""
        return DRPATarget(np.asarray(mf.mo_energy, float),
                          self.hessian_factor(mol, mf), self.nocc, self.grid,
                          getattr(self.factorization, 'direct', False))

    def hessian(self, mol=None, mf=None):
        """(d2E_0/dR dR as (natm, natm, 3, 3), E_0, diagnostics), analytic,
        on this chain's frozen quadrature and factorization: the second
        derivative of the energy whose force `total_gradient` returns. The
        gas phase; the fold and a dressed interaction are refused. The
        diagnostics carry the ground-state record (`ground_record`) and
        'numerical_flags', every flag the call and the mean field raised."""
        return self._hessian(mol, mf, None, f'{type(self).__name__}.hessian')

    def hessian_vectors(self, vectors, mol=None, mf=None):
        """(H v as (3 natm, k), E_0, diagnostics): `hessian` applied to k
        nuclear directions, the columns of `vectors` (Cartesian,
        atom-major); one response solve of the correlated Lagrangian each."""
        return self._hessian(mol, mf, vectors,
                             f'{type(self).__name__}.hessian_vectors')

    def _hessian(self, mol, mf, vectors, what):
        if self.fold:
            raise NotImplementedError(f'{what}: the continuum fold is not '
                                      'differentiated twice')
        mol, mf = self.mean_field(mol, mf)
        if vectors is not None:
            vectors = direction_columns(vectors, mol)
        raised = list(getattr(mf, 'flags', None) or [])
        with collecting(raised):
            self.flag_scf_quality(mf, what)
            with ranks_share_mean_field_columns(mf):
                tangents = self.hessian_tangents(mol, mf, what)
                part = self.lagrangian_part(
                    mol, mf, what, tangents, self.hessian_target(mol, mf),
                    exx_double_counting_Y(mf, self.nocc), double_counting=True,
                    vectors=vectors)
                hess = self.with_mean_field(mf, tangents, part, vectors)
            hess = lockstep(hess)
            e_c = self.ground_state(mol, mf).terms['E_c^dRPA']
        e_0, record = self.ground_record(mol, mf, e_c)
        return hess, e_0, dict(record, numerical_flags=gathered(raised))

    def field_columns(self, operators, mol=None, mf=None):
        """(k, natm, 3): the derivative of d(E_0 - E_ref)/dR with the
        strength of each real symmetric one-electron operator (nao, nao),
        its matrix fixed over the atomic orbitals."""
        what = f'{type(self).__name__}.field_columns'
        if self.fold:
            raise NotImplementedError(f'{what}: the continuum fold is not '
                                      'differentiated twice')
        mol, mf = self.mean_field(mol, mf)
        return self.lagrangian_part(
            mol, mf, what, self.hessian_tangents(mol, mf, what),
            self.hessian_target(mol, mf), exx_double_counting_Y(mf, self.nocc),
            double_counting=True, fields=operators)

    def correlation_density(self, mol=None, mf=None):
        """(D, E_c): D = d(E_0 - E_ref)/dh in the AO basis (spin-summed, nao^2): the
        orbital-relaxed density of E_c^dRPA and, on a Kohn-Sham reference, of
        the double-counting term E_x^exact - E_xc, so that D_ref plus it is
        the relaxed density of E_0 = E_HF + E_c^dRPA and Tr[D h] the
        first-order change of E_0 under any one-electron perturbation h.

        The reverse pass of `correlation_gradient` up to the orbital
        branch's inputs only (`OrbitalCapture(density_only=True)`, as
        `ExcitedStateChain.excitation_density`), whose forward gives E_c
        on the same mean field, and the multiplier solved
        with the mean field's own kernel (`relaxed_multiplier`,
        environment=False): any charges in the mean field's core Hamiltonian
        are a fixed external field (the scheme-B loop's partition,
        `gradients.gwbse.state_model`). Costs a correlation gradient short
        of its nuclear assembly. A mean field a force would flag is warned
        about and flagged (`flag_scf_quality`)."""
        mol, mf = self.mean_field(mol, mf)
        capture = OrbitalCapture(density_only=True)
        self._orbital_capture = capture
        try:
            e_c = self.correlation_gradient(mol, mf)[1]
        finally:
            self._orbital_capture = None
        # a force of E_0 + Omega on this mean field sums the multiplier with
        # the excitation's held solve instead of solving (`SummedMultiplier`)
        density, self._density_multiplier = self._relaxed_density(mf, capture)
        return density, float(e_c)

    def _relaxed_density(self, mf, capture):
        """(D, its `SolvedMultiplier`): the AO density of the orbital branch's
        inputs a reverse pass left in `capture`, in the charges held."""
        gammas = [np.diag(e) if e.ndim == 1 else e for e, _ in capture]
        gamma, solved = relaxed_multiplier(mf, sum(gammas), self.nocc,
                                           Y_extra=sum(y for _, y in capture),
                                           environment=False,
                                           numerics=self.settings)
        C = np.asarray(mf.mo_coeff, float)
        return C @ (gamma + solved.lam) @ C.T, solved

    def total_gradient(self, mol=None, mf=None):
        """(dE/dR, E, diagnostics): d E_HF[D]/dR at fixed coefficients
        (`reference_force`) plus dE_c/dR with its orbital response.

        A density-fitted reference gets pyscf's density-fitted gradient,
        auxiliary-basis response included, so E_HF and its derivative are the
        same functional.
        """
        mol, mf = self.mean_field(mol, mf)
        a = self.correlation_adjoints(mol, mf)
        with self.phase('ground_assembly'):
            g_c, diags = self.nuclear_gradient(
                mol, mf, a.auxmol, a.crd, a.x_mo, a.eps_bar, a.x_bar, a.d_bar,
                y_extra=a.y_extra, root_bar=a.root_bar,
                kernel_bar=a.kernel_bar)
        with self.phase('ground_reference_force'):
            g_0 = self.reference_force(mf)
        e_0, record = self.ground_record(mol, mf, a.e_c)
        return g_0 + g_c, e_0, dict(diags, **record)

    def ground_record(self, mol, mf, e_c):
        """(E_0, the force record's ground-state fields) at (mol, mf) with
        E_c = e_c: E_c, the mean field's energy, E_HF and the terms of E_0."""
        e0 = ground_state_energy(declared_ground_state(mf, 'rpa'), mf, mol,
                                 e_corr=e_c)
        e_hf = e0.terms['E_ref'] + e0.terms['E_x^HF - E_xc']
        return e0.total, dict(e_c=float(e_c), e_scf=mf.e_tot, e_hf=e_hf,
                              e0_terms=e0.terms)

    # ------------------------------------------- the potential-energy surface
    def total_energy(self, mol=None, mf=None):
        """E_HF + E_c^dRPA in Hartree: the surface a property routine steps on."""
        return self.energy(mol, mf)[0]

    def _refrozen(self, mol, factorization, mf, walked, qp_floor):
        """The same surface with radii, layout, frames and grids rebuilt at
        `mol` (`FactorChain.refreeze`). Nothing here is keyed to orbitals, so
        `walked` carries nothing over.

        The tau count and the frequency quadrature are carried over as resolved
        integers rather than re-derived: a quadrature that changes size between
        two geometries makes them two different functionals whose energies do
        not compare. The environment is the same object; it rebuilds itself
        around the new atoms.

        The fold travels for the same reason the quadrature does: it is a
        choice of FUNCTIONAL, and a walk that changed it at the first
        refreeze would compare two surfaces. The factorization's settings
        travel inside `factorization`.
        """
        return type(self)(mol, self.scf_factory, numerics=self.settings,
                          mf=mf, environment=self.environment,
                          factorization=factorization,
                          carried=self.carried_grids())

    def carried_grids(self):
        """The resolved dRPA quadrature a refreeze or a restore starts from."""
        return CarriedGrids(ntau_rpa=int(self.ntau),
                            nfreq_rpa=len(self.grid.omega_points))

    def settings_record(self):
        """The chain's choices besides its factorization: the resolved
        quadratures, the fold and the tile cap."""
        return {'ntau': int(self.ntau), 'nfreq': len(self.grid.omega_points),
                'fold': self.fold, 'tile_gb': self.tile_gb}

    def to_record(self):
        """Everything this surface froze, for `from_record`: the reference
        geometry, its settings, the factorization, the reference mean
        field's ISDF-K pair layout and the atomic frames and pivoted points
        its ISDF-K fit stands on (`scf_frames`, None without one). The
        `Numerics` is the one asked for and the resolved quadrature is
        `carried`, as a refreeze carries it."""
        return {'class': f'{type(self).__module__}:{type(self).__qualname__}',
                'mol0_coords': np.array(self.mol0.atom_coords(), float),
                'settings': self.settings_record(),
                'numerics': self.settings,
                'carried': self.carried_grids(),
                'factorization': self.factorization.to_record(),
                'scf_layout': self.scf_layout(),
                'scf_frames': (None if self.scf_frames is None
                               else self.scf_frames.to_record())}

    @classmethod
    def from_record(cls, record, mol, scf_factory, environment=None, mf=None,
                    factorization=None):
        """The surface `to_record` wrote, rebuilt without deriving any
        convention again: one SCF at its reference geometry (or `mf`), the
        recorded factorization (or `factorization`, the same one another half
        already read back) and the resolved quadratures."""
        # the reference SCF fits on the recorded frames, points and pair
        # layout, so a resume (on any machine) pivots nothing again, also for
        # a surface a refreeze loop's pass 2 rebuilt on a held fit
        frames, fit = recorded_scf_fit(record)
        with fit:
            chain = cls(molecule_at(mol, record['mol0_coords']), scf_factory,
                        environment=environment, mf=mf,
                        factorization=(FrozenFactorization.from_record(
                            record['factorization']) if factorization is None
                            else factorization),
                        numerics=record['numerics'],
                        carried=record.get('carried'))
        if (frames is None and chain.scf_frames is not None
                and 'scf_frames' not in record):
            flag('scf_pivots_not_recorded',
                 'this chain record was written before the reference SCF\'s '
                 'frames and pivoted points were kept: they are derived afresh '
                 'at the reference geometry, which equals the recorded run on '
                 'one BLAS stack and can differ in near-tied pivots across '
                 'machines', RuntimeWarning, stacklevel=3)
        chain.hold_scf_layout(record['scf_layout'])
        return chain

    def label(self):
        """The state and the method, for a log line or a relaxation record."""
        return f'dRPA ground state / {self.basis}'


def correlation_screening(environment):
    """`environment` as a correlation energy's fluctuations see it: a continuum
    in equilibrium answers with its non-equilibrium partner (response at
    eps_inf, pole g(iw)); everything else is returned as it is."""
    partner = getattr(environment, 'non_equilibrium_partner', None)
    return environment if partner is None else partner()
