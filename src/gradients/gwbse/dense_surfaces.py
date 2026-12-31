"""Potential energy surfaces on the DENSE quasi-boson route.

The N-electron ground state, the N+/-1 quasiparticle states and the excited
states of the Bethe-Salpeter equation, each behind the `PotentialEnergySurface`
protocol so `src.properties.optimize` can relax them. Their cubic counterparts
are `RPAGroundStateChain` and `ExcitedStateChain`; these hold the full (pq|rs)
instead of factorizing it, which bounds them at a few hundred basis functions
and makes them the reference the cubic route is checked against.

A DIFFERENCE OF TWO MINIMA MUST COME OFF ONE ROUTE. An adiabatic ionization
potential is min E^{N-1} - min E^N, and whatever ground-state energy sits
inside the first has to be the second: the Tamm-Dancoff quasiparticle surface
carries no correlation energy, so its partner is the bare mean field, not
E_HF + E_c. Pairing them wrongly leaves -E_c in the difference, which wears the
units of an ionization potential while being several eV of correlation energy.

UNDER RANKS every rank runs these surfaces whole: nothing here divides, and
every term -- the mean field's force, the four-index transform, the
integral derivatives -- is pyscf's threaded arithmetic, whose OpenMP GEMM adds
its partial sums in thread-arrival order and so does not repeat its bits from
one rank to the next. Each energy and force a surface returns is therefore one
`lockstep` of what the call computed: rank 0's on every rank, and serially the
value itself.
"""
import functools

import numpy as np
from pyscf import gto, scf
from pyscf.df.addons import make_auxmol

from src.Base.numerics.constants import (QP_KS_BLOCK_SWITCH, QP_OFFDIAGONAL_AT,
                                         QP_WINDOW_Z_MIN, SPAN_HELD_TOL)
from src.Base.numerics.constants import (HARTREE_TO_EV, QP_ORDER_SEARCH,
                                         SCF_DIFFERENTIABLE_GRAD_TOL, SCF_MAX_CYCLE,
                                         SCF_INCORE_MEMORY_FRACTION,
                                         SCF_TIGHT_CONV_TOL)
from src.Base.declaration import (ChargedExcitation, Excitation,
                                  SurfacePhysics)
from src.SingleReference.common.eri_blocks import MOEriBlocks, df_eri_mo, mo_eri
from src.Base.environment_seam import environment_of
from src.Base.numerics.numerics import required_numerics
from src.Base.factorization.isdf_jk import (exchange_realization, frozen_span,
                                            held_in_span, own_cut_span)
from src.gradients.isdf_mean_field import mean_field_skeleton_force
from src.Base.utils.timing import stage
from src.Base.numerical_flags import collecting, flag, gathered
from src.Base.utils.parallel.mpi_grid import lockstep
from src.Base.utils.parallel.threads import blas_single_threaded
from src.SingleReference.GW.qp_states import valence_qp_states
from src.SingleReference.LinearResponse.rpa_energy import (declared_ground_state,
                                                           ground_state_energy)
from src.Base.pyscf.dispersion import refuse_dispersion_under_rpa
from src.Base.pyscf.pyscf_interface import require_closed_shell, xc_hybrid_coeff
from src.gradients.grad_engine import correlation_gradients
from src.gradients.surface import PotentialEnergySurface
from src.gradients.evaluation import GeometryCache
from src.gradients.gwbse.state_following import (CasidaSolution,
                                                 StateFollower)
from src.gradients.gwbse.diagnostics import chain_diagnostics
from src.gradients.rpa.exchange_double_counting import (exx_double_counting_Y,
                                                        exx_double_counting_skeleton)
from src.gradients.gwbse.static_correction import (qp_xc_correction_Y,
                                                   qp_xc_correction_matrix,
                                                   qp_xc_correction_skeleton)
from src.gradients.gwbse.quasi_boson_hamiltonian import (QB_QP_MODES,
                                                         QBHamiltonian,
                                                         viable_orbitals)
from src.SingleReference.GW.qp_solve import static_exchange_diagonal
from src.gradients.gwbse.qp_ks_block import flag_diagonal_near_degenerate
from src.gradients.gwbse.qp_frozen_blend import FrozenShiftBlend
from src.gradients.gwbse.quasi_boson_adjoint import (BSEqbAdjoint as BSEqb,
                                                     QPqbAdjoint as QPqb)
from src.gradients.gwbse.targets import (add_z_contribution, rpa_ab,
                                         rpa_partials, rpa_partials_tangent,
                                         qp_partials_with_shift, solve_Z)
from src.gradients.hessian_engine import (correlation_hessian,
                                          correlation_hessian_vectors,
                                          kohn_sham_correlation_hessian,
                                          mean_field_hessian)
from src.gradients.orbital_tangents import (MOTangents, refuse_oversized,
                                            refuse_unsupported_mean_field)
from src.gradients.df_second_derivative import FittedIntegrals
from src.gradients.gwbse.quasi_boson_tangent import OmegaTangent
from src.gradients.gwbse.quasi_boson_hamiltonian_tangent import (
    OmegaHamiltonianTangent)

#: How many virtual orbitals above the Fermi level are searched for the
#: quasiparticle LUMO; see `constants.QP_ORDER_SEARCH`.
ATTACHMENT_SEARCH = QP_ORDER_SEARCH

#: The ground states `DenseBSESurface` puts under its excitation: 'rpa'
#: E_HF[rho] + E_c^dRPA, 'dft' the mean field's own E_KS.
GROUND_KINDS = ('rpa', 'dft')

# Paper Table I: how the four variants are named and what each one means.
# (screening of BOTH the G0W0 step and the BSE kernel, BSE eigenproblem)
VARIANTS = {
    'BSE@GW':          dict(screening='rpa', bse_tda=False),
    'BSEtda@GW':       dict(screening='rpa', bse_tda=True),
    'BSE@GWtda':       dict(screening='tda', bse_tda=False),
    'BSEtda@GWtda':    dict(screening='tda', bse_tda=True),
}


def tight_rhf(mol):
    """The default reference: unfitted, and converged tightly enough to
    differentiate.

    The gradient Lagrangian assumes the occupied-virtual Fock block vanishes,
    so a loose SCF biases the force rather than degrading it gracefully; and a
    density-fitted mean field gives different orbitals, which the quasiparticle
    energy inherits directly. An SCF that stops short is warned about and
    kept where it stopped, with the named flag 'scf_not_converged'
    (`numerical_flags.flag`), which it also carries in `mf.flags`: a
    gradient read off it later names it (`flags_in_diagnostics`).

    Whether the integrals are held in memory is decided from the molecule
    and max_memory alone, never from what the process already holds, so the
    same molecule gives the same reference bits in any process
    (`SCF_INCORE_MEMORY_FRACTION`).
    """
    mf = scf.RHF(mol)
    mf.conv_tol = SCF_TIGHT_CONV_TOL
    mf.conv_tol_grad = SCF_DIFFERENTIABLE_GRAD_TOL
    mf.max_cycle = SCF_MAX_CYCLE
    if mol.nao_nr() ** 4 / 1e6 < SCF_INCORE_MEMORY_FRACTION * mf.max_memory:
        mf._eri = mol.intor('int2e', aosym='s8')
    else:
        mf.direct_scf = False
    with blas_single_threaded():
        mf.kernel()
    if not mf.converged:
        text = (f'the SCF did not converge in {mf.max_cycle} cycles; it is kept '
                f'where it stopped, and what follows carries its residual')
        flag('scf_not_converged', text, RuntimeWarning)
        mf.flags = [{'flag': 'scf_not_converged', 'message': text}]
    return mf


def flags_in_diagnostics(gradient):
    """A surface's `gradient(mol, mf)` -> (dE/dR, E, diagnostics), whose
    diagnostics also carry 'numerical_flags': every named flag the call
    raised on any thread or rank and those of the mean field it was handed
    (`mf.flags`, `tight_rhf`), each once. The surface keeps them in
    `numerical_flag_log` with the nuclei they were raised at, which its
    records read (`diagnostics.log_entries`)."""
    @functools.wraps(gradient)
    def recorded(self, mol=None, mf=None):
        raised = list(getattr(mf, 'flags', None) or [])
        with collecting(raised):
            grad, energy, diagnostics = gradient(self, mol, mf)
        raised = gathered(raised)
        log = self.__dict__.setdefault('numerical_flag_log', [])
        held = {(e['flag'], e['message']) for e in log}
        where = np.asarray((mol or self.mol0).atom_coords(), float).tolist()
        log.extend(dict(e, geometry=where) for e in raised
                   if (e['flag'], e['message']) not in held)
        return grad, energy, dict(diagnostics, numerical_flags=raised)
    return recorded


#: The letter's quasiparticle window: all valence occupied, nocc+10 virtual.
#: Production owns the set a declaration resolves to, so this route and the
#: cubic one cannot drift into two windows under one name.
qp_window = valence_qp_states


def kohn_sham_gradient_correction(mol, mf, nocc, qp_weights=None):
    """(Y_extra, g_extra): what a Kohn-Sham reference adds to a dense gradient.

    Two energies on these surfaces are not the mean field's own when the
    reference is Kohn-Sham, and both terms are carried here.

    E_0 is E_HF[rho], not E_KS: the exact-exchange double counting
    E_x^exact - E_xc rides along with it, `exx_double_counting_Y` being its
    orbital response -- which enters the Lagrangian BEFORE the multiplier solve,
    since it shares Lambda with everything else -- and
    `exx_double_counting_skeleton` its skeleton.

    A quasiparticle energy carries the static shift <p|Sigma_x - v_xc|p> as
    well; `qp_weights` is d eps^QP / d delta_p per orbital, the root's own
    quasiparticle weight, and None where no shift was applied.

    These are the production routines the cubic chain differentiates, so the
    two routes mean the same thing by them; the first pair is the one
    `FactorChain.kohn_sham_gradient_correction` hands its chain. It tests the
    reference's exchange fraction and returns EXACT zeros on Hartree-Fock, so
    this route's Hartree-Fock numbers -- the oracle every cubic gate is
    measured from -- are bit-unchanged. The shift's pair is a difference of
    Coulomb/exchange builds and cancels only numerically there, which is why no
    shift is applied to a Hartree-Fock reference in the first place.
    """
    y = exx_double_counting_Y(mf, nocc)
    g = exx_double_counting_skeleton(mf, mol)
    if qp_weights is None:
        return y, g
    return (y + qp_xc_correction_Y(mf, qp_weights, nocc),
            g + qp_xc_correction_skeleton(mf, qp_weights, nocc))


def refuse_a_solvated_mean_field(mf, surface, force=False):
    """Refuse a mean field carrying a continuum where the dense route cannot see it.

    Two quantities on this route are blind to one. `mo_eri` is a raw
    four-index transform of the BARE interaction and consults no environment,
    so E_c^dRPA here is the correlation energy of v alone, while a polarizable
    environment dresses every post-SCF interaction, v -> v + vtilde, and
    `RPAGroundStateChain` on the SAME mean field builds E_c from the dressed
    one: the two are different functionals, against the tolerance a relaxed
    geometry needs. And every force here (`force=True`) differentiates a
    Lagrangian with no reaction-field response: the orbital multipliers solve
    against the gas-phase Fock response and the skeleton reads the bare
    one-electron Hamiltonian, so the cavity's answer to the moving density and
    nuclei is missing from every dense gradient, whatever the screening.

    TWO MARKERS, EITHER OF WHICH IS A CONTINUUM. pyscf's PCM sits on the mean
    field as `with_solvent` and has already relaxed the orbitals inside the
    reaction field; an `Environment` reaches post-SCF code as the attached
    `with_screening` and dresses the interaction. The second is asked through
    the environment's `screens`, the basis-free half of `dresses_interaction`:
    this route expands (pq|rs) in no auxiliary basis, and building a kernel in
    one only to learn that it exists would be evaluating the reaction field to
    discover there is one. Fixed point charges screen nothing and are left
    alone.

    The check sits where E_c or the force is formed rather than on the stored
    factory, so a mean field handed straight to a surface cannot walk past it.
    """
    environment = environment_of(mf)
    if hasattr(mf, 'with_solvent'):
        carries = 'its SCF was relaxed inside a PCM reaction field'
    elif getattr(environment, 'screens', True):
        carries = f'{environment!r} is attached to it and dresses v'
    else:
        return
    if force:
        raise ValueError(
            f'{surface} differentiates a Lagrangian with no reaction-field '
            f'response -- gas-phase orbital multipliers and the bare '
            f'one-electron skeleton -- but this mean field carries a '
            f'continuum: {carries}. The force would omit the cavity\'s response '
            f'to the moving density and nuclei, and would not be the '
            f'derivative of any energy this surface reports. Use '
            f'ExcitedStateChain, or RPABSESurface / RPAQPSurface, which '
            f'differentiate an environment through the auxiliary metric. '
            f'The energies (`total_energy`, `excitation`) are not '
            f'refused by this.')
    raise ValueError(
        f'{surface} reports E_HF + E_c^dRPA built from the BARE (pq|rs), but '
        f'this mean field carries a continuum: {carries}. The dense route has '
        f'no way to see it, so the correlation energy it would return is a '
        f'different functional from the one the cubic chain returns on the '
        f'same mean field. Use RPAGroundStateChain, or RPABSESurface / '
        f'RPAQPSurface composed on it, which carry the environment through '
        f'the auxiliary metric. Excitation energies and quasiparticle levels '
        f'are differences and are unaffected.')


def refuse_a_foreign_mean_field(mf, mol, surface):
    """Refuse a mean field converged at another geometry than `mol`.

    The post-SCF integrals and their skeleton derivatives are built at `mol`,
    while the core Hamiltonian and the mean field's own force read `mf.mol`:
    on two geometries the energy and force are a mixture of both, of the right
    shape and meaning neither.
    """
    if not np.array_equal(mf.mol.atom_coords(), mol.atom_coords()):
        raise ValueError(
            f'{surface} was handed a mean field converged at another geometry '
            f'than the molecule it evaluates: converge the mean field at this '
            f'geometry, or pass mf=None.')


def mean_field_integrals(mf, mol):
    """How the mean field's two-electron integrals are represented: ('exact',
    None), ('df', its auxiliary molecule at `mol`) for a pyscf density-fitted
    SCF, or ('isdf', None) for an ISDF-K one (DF Coulomb, interpolated
    exchange), which no dense post-SCF step reproduces."""
    realization = exchange_realization(mf)
    if realization == 'df':
        return 'df', make_auxmol(mol, mf.with_df.auxbasis)
    return realization, None


def auxiliary_molecule(mol, auxbasis):
    """The auxiliary basis on THIS geometry, or None without one.

    Built from `atom_coords()`, the coordinates the integrals are evaluated
    at, so the energy and the gradient fit in one auxiliary basis by
    construction rather than by two spellings of the same geometry.
    """
    if auxbasis is None:
        return None
    return gto.M(atom=[(mol.atom_symbol(i), tuple(c)) for i, c
                       in enumerate(mol.atom_coords())],
                 unit='Bohr', basis=auxbasis, verbose=0)


def refuse_mismatched_integrals(mf, mol, auxmol, surface):
    """Refuse a force whose mean field and post-SCF step use different (pq|rs).

    The gradient engine (`correlation_gradients`) folds the Fock matrix's
    dependence on the orbitals, and solves the orbital multipliers, with the
    post-SCF integrals `eri_mo`, while the mean field's own force comes from
    the mean field. Both are the derivative of one energy only when the mean
    field was converged with those same integrals: exact on exact, or
    density-fitted in the auxiliary basis the post-SCF step fits in. A
    DF-RHF reference under exact post-SCF integrals, or an exact one under
    `auxbasis=`, returns a force 6e-5 Ha/Bohr off its own energy on water/
    cc-pVDZ; `DenseRPASurface` and `QuasiparticleSurface` on the exact
    tensor return forces 2.2e-6 and 6.7e-7 Ha/Bohr off on a DF-RHF there
    (unfitted: 2e-9 to 4e-9, a central difference's truncation). The energy is a well-defined functional either way (the RI
    step of the dense-vs-cubic decomposition is an exact reference with an
    `auxbasis`), so only the force is refused.

    auxmol: the post-SCF auxiliary molecule, None for exact integrals.

    A Kohn-Sham mean field fitted in its own auxiliary basis under post-SCF
    integrals fitted in another is a force, not a mismatch: on such a
    reference the Fock partial and its multipliers are taken on the mean
    field's own operators (`kohn_sham_correlation_gradients`) and only the
    target's explicit (pq|rs) partial meets the post-SCF tensor, so each term
    is differentiated on the integrals it was evaluated with. That is the
    density-fitted chain's split (the mean field's J and K in its -jkfit set,
    the GW and BSE factors in -ri). On Hartree-Fock the Fock is folded from
    the post-SCF tensor and the pair is refused as before.
    """
    kind, mf_aux = mean_field_integrals(mf, mol)
    if (kind == 'df' and auxmol is not None and xc_hybrid_coeff(mf)[0]):
        return
    fitted_in = (getattr(getattr(mf, 'with_df', None), 'auxbasis', None)
                 or "pyscf's default JK-fitting set")
    if kind == 'isdf':
        why = ('the mean field is ISDF-K (interpolated exchange), which no '
               'dense post-SCF integral reproduces')
    elif kind == 'df' and auxmol is None:
        why = (f'the mean field is density-fitted in '
               f'{fitted_in} '
               f'and the post-SCF integrals are exact (auxbasis=None)')
    elif kind == 'exact' and auxmol is not None:
        why = (f'the mean field is unfitted and the post-SCF integrals are '
               f'fitted in {auxmol.basis!r}')
    elif kind == 'df' and mf_aux._basis != auxmol._basis:
        why = (f'the mean field is density-fitted in '
               f'{fitted_in} '
               f'and the post-SCF integrals in {auxmol.basis!r}')
    else:
        return
    use = (' with auxbasis=None, or a density-fitted one with auxbasis= its '
           'own auxiliary basis.')
    raise ValueError(
        f'{surface} differentiates its post-SCF step with the mean field\'s '
        f'orbital response built from the post-SCF integrals, but {why}: the '
        f'force would not be the derivative of the energy this surface '
        f'reports (6e-5 Ha/Bohr off on water/cc-pVDZ). Use an unfitted mean '
        f'field{use} The energies are not refused by this.')


def orbital_count(mf):
    """The mean field's number of orbitals: the AO count, or fewer where its
    basis was cut (a span, `isdf_jk.span_confined`). Every MO-sized array of
    the dense surfaces takes this, never `mol.nao`."""
    return int(np.shape(mf.mo_coeff)[-1])


def span_held_factory(factory, mf0):
    """(factory, hold): `factory` whose every SCF is solved in the span of the
    reference mean field `mf0`, and `hold(mf)`, a mean field handed in held
    to that span; `factory` itself and the identity where `mf0` keeps every
    direction.

    A factory that cuts the basis (`span_confined`) takes the canonical cut
    at each geometry, so the span turns with the overlap, and the force
    misses that turning: on HCN cc-pVDZ with one direction cut, the dense
    BSE force is 1e-3 Ha/Bohr off the finite difference, and 4e-7 off it in
    the frozen span. The span is therefore frozen at the reference exactly
    as `ReferenceMeanField.mean_field` freezes it for the chains:
    `frozen_span` around the factory, or `held_in_span` on a mean field its
    factory (or pyscf) cut by itself, or one handed in whose orbitals leave
    the reference's span (solved again there, from its own density). The
    count is the reference's at every geometry."""
    basis = getattr(mf0, 'span_basis', None)
    if basis is None:
        basis = own_cut_span(mf0)
    if basis is None:
        return factory, lambda mf: mf
    reference = getattr(mf0, 'span', None) or {}

    def hold(mf):
        C = np.asarray(mf.mo_coeff)
        S = mf.mol.intor('int1e_ovlp')
        inside = basis @ np.linalg.solve(basis.T @ S @ basis,
                                         basis.T @ S @ C)
        if C.shape[1] == basis.shape[1] and \
                np.max(np.abs(inside - C)) <= SPAN_HELD_TOL * max(1.0, np.max(np.abs(C))):
            return mf
        return held_in_span(mf, basis, reference)

    def held(mol):
        with frozen_span(basis):
            mf = factory(mol)
        if not (getattr(mf, 'span', None) or {}).get('frozen'):
            mf = held_in_span(mf, basis, reference)
        return mf
    return held, hold


def mean_field_at(surface, mol, mf):
    """The mean field a dense surface evaluates on at `mol`: its factory's
    (`span_held_factory`), or `mf` handed in, held to the surface's span; an
    open shell is refused (`require_closed_shell`)."""
    mf = surface._scf(mol) if mf is None else surface._hold(mf)
    require_closed_shell(mf, type(surface).__name__, mol)
    return mf


class DenseRPASurface(PotentialEnergySurface):
    """E_0 = E_HF + E_c^dRPA on the dense quasi-boson route.

    The N-electron partner of `QuasiparticleSurface`, and the reason it exists:
    an ADIABATIC ionization potential is the difference of two minima, one on
    each surface, and the two have to come off the same route or the difference
    carries the route's error instead of the ionization. `RPAGroundStateChain`
    is the same energy on the cubic space-time factorization -- correct, and not
    interchangeable with this one at the tolerance a relaxed geometry needs.

    E_c is variational in the RPA amplitudes, so there is no amplitude
    multiplier here and no Z vector: the only response is the mean field's,
    which the orbital Lagrangian in `correlation_gradients` already carries.

    The starting point is free. On a Kohn-Sham reference E_0 is E_HF[rho] and
    not E_KS -- adding E_c^dRPA to the latter would count the correlation
    inside E_xc twice -- and the exact-exchange double counting that repairs it
    carries its own gradient, `kohn_sham_gradient_correction`.

    A mean field carrying a continuum is REFUSED rather than ignored: the
    interaction here is bare and a polarizable environment dresses it, so
    silently computing E_c[v] on one is `refuse_a_solvated_mean_field`'s job.

    numerics: the run's `Numerics`, which the force's orbital-response
    (multiplier) solve reads; a surface without one gives energies and
    refuses a force.

    auxbasis: None for the exact (pq|rs), or the auxiliary basis the
    integrals are fitted in, as `DenseBSESurface` takes it: E_0 of an excited
    surface fitted in one basis is this surface fitted in the same one, so
    the two minima of an adiabatic energy stand on one set of integrals.
    """

    #: The ingredients this surface provides (`surface.INGREDIENT_DOCS`).
    INGREDIENTS = frozenset({'mean_field', 'physics', 'force_integrals',
                             'hessian'})

    def __init__(self, mol, scf_factory=None, numerics=None, auxbasis=None):
        self.mol0 = mol
        self._scf = scf_factory or tight_rhf
        self.response_numerics = numerics
        self.auxbasis = auxbasis
        # The starting point is free -- Kohn-Sham included -- so the functional
        # is read off the mean field rather than assumed.
        mf = self._scf(mol)
        self.physics_ground_state = declared_ground_state(mf, 'rpa')
        self._scf, self._hold = span_held_factory(self._scf, mf)

    def mean_field(self, mol=None, mf=None):
        """(mol, mf): the mean field this surface evaluates on -- a gas-phase
        surface, so the factory's own; `mf` given is used as it is."""
        mol = self.mol0 if mol is None else mol
        return mol, mean_field_at(self, mol, mf)

    def scf_factory(self, mol):
        return self._scf(mol)

    def correlation_energy(self, mol, mf):
        """E_c^dRPA in Hartree at (mol, mf), the trace formula on the RPA
        block the build holds."""
        return float(self._build(mol, mf)[3].qb.e_corr())

    def _build(self, mol, mf=None):
        mf = mean_field_at(self, mol, mf)
        refuse_a_foreign_mean_field(mf, mol, 'DenseRPASurface')
        refuse_a_solvated_mean_field(mf, 'DenseRPASurface')
        nocc = mol.nelectron // 2
        auxmol = auxiliary_molecule(mol, self.auxbasis)
        eri = (mo_eri(mf, mol) if auxmol is None
               else df_eri_mo(mol, auxmol, mf.mo_coeff))
        return mf, eri, nocc, QPqb(mf.mo_energy, eri, nocc, screening='rpa')

    def force_integrals(self, mol=None, mf=None):
        """Refuse a mean field whose integrals this surface's force cannot
        differentiate (`refuse_mismatched_integrals`), without a post-SCF
        step: what a driver checks before its first walk."""
        mol, mf = self.mean_field(mol, mf)
        refuse_mismatched_integrals(mf, mol,
                                    auxiliary_molecule(mol, self.auxbasis),
                                    'DenseRPASurface')

    @property
    def physics(self):
        """What this surface computes: E_0 alone, in the gas phase.

        `refuse_a_solvated_mean_field` refuses a dressed mean field, so the
        environment of this declaration is never anything but
        `SurfacePhysics`'s default.
        """
        return SurfacePhysics(self.physics_ground_state, None)

    def total_energy(self, mol=None, mf=None):
        mol = self.mol0 if mol is None else mol
        mf, _, _, qp = self._build(mol, mf)
        return lockstep(ground_state_energy(declared_ground_state(mf, 'rpa'),
                                            mf, mol,
                                            e_corr=qp.qb.e_corr()).total)

    @flags_in_diagnostics
    def total_gradient(self, mol=None, mf=None):
        """(dE_0/dR, E_0, diagnostics), fully analytic."""
        numerics = required_numerics(self.response_numerics,
                                     'DenseRPASurface.total_gradient')
        mol = self.mol0 if mol is None else mol
        mf = mean_field_at(self, mol, mf)
        self.force_integrals(mol, mf)
        mf, eri, nocc, qp = self._build(mol, mf)
        e0 = ground_state_energy(declared_ground_state(mf, 'rpa'), mf, mol,
                                 e_corr=qp.qb.e_corr())
        g_fock, g_eri = rpa_partials(qp.qb, nocc, orbital_count(mf))
        y_extra, g_extra = kohn_sham_gradient_correction(mol, mf, nocc)
        (g_corr,), (diag,) = correlation_gradients(
            mol, mf, [(g_fock, g_eri, y_extra)], eri_mo=eri,
            auxmol=auxiliary_molecule(mol, self.auxbasis), numerics=numerics)
        grad = mean_field_skeleton_force(mf) + g_corr + g_extra
        return lockstep((grad, e0.total, {
            'e_corr': float(qp.qb.e_corr()),
            'e0_terms': e0.terms,
            'stationarity': float(diag['stationarity'])}))

    @flags_in_diagnostics
    def hessian(self, mol=None, mf=None):
        """(d2E_0/dR dR as (natm, natm, 3, 3), E_0, diagnostics), fully
        analytic: the mean field's own Hessian plus the correlation's
        (`hessian_engine.correlation_hessian`), whose target tangent is the
        boson densities' (`RPAAdjoint.boson_density_tangent`).

        Exact integrals or integrals fitted in this surface's auxiliary
        basis (`df_second_derivative`). A Kohn-Sham reference (LDA, GGA,
        hybrids) takes `kohn_sham_correlation_hessian`, which carries
        the exact-exchange double counting E_HF[rho] - E_KS[rho] and the
        moving grid; a meta-GGA one is refused."""
        numerics = required_numerics(self.response_numerics,
                                     'DenseRPASurface.hessian')
        mol = self.mol0 if mol is None else mol
        mf = mean_field_at(self, mol, mf)
        self.force_integrals(mol, mf)
        refuse_unsupported_mean_field(mf, 'DenseRPASurface.hessian')
        refuse_oversized(mol, 'DenseRPASurface.hessian')
        mf, eri, nocc, qp = self._build(mol, mf)
        qb, norb = qp.qb, orbital_count(mf)
        e0 = ground_state_energy(declared_ground_state(mf, 'rpa'), mf, mol,
                                 e_corr=qb.e_corr())
        gammaF, Gamma4 = rpa_partials(qb, nocc, norb)

        def tangent(dF, deri):
            dA, dB = rpa_ab(dF, deri, nocc)
            return rpa_partials_tangent(qb, dA, dB, nocc, norb)

        auxmol = auxiliary_molecule(mol, self.auxbasis)
        fit = None if auxmol is None else FittedIntegrals(mol, auxmol)
        tangents = MOTangents(mf, eri, numerics, fit=fit)
        if xc_hybrid_coeff(mf)[0]:
            y_extra, _ = kohn_sham_gradient_correction(mol, mf, nocc)
            h_corr = kohn_sham_correlation_hessian(
                mol, mf, gammaF, Gamma4, tangent, eri, y_extra,
                numerics=numerics, tangents=tangents, fit=fit)
        else:
            h_corr = correlation_hessian(mol, mf, gammaF, Gamma4, tangent,
                                         eri, numerics=numerics,
                                         tangents=tangents, fit=fit)
        h_mf = mean_field_hessian(mf, tangents)
        return lockstep((h_mf + h_corr, e0.total,
                         {'e_corr': float(qb.e_corr()),
                          'e0_terms': e0.terms}))

    def refreeze(self, mol, mf=None):
        """Nothing is frozen on this surface; the copy is for the protocol.
        mf: not read; the surface converges its own SCF at `mol`."""
        return DenseRPASurface(mol, self._scf, numerics=self.response_numerics,
                               auxbasis=self.auxbasis)

    def identity(self):
        """None: this surface freezes nothing that its forces could be told
        apart by (`surface_identity`)."""
        return None

    def label(self):
        return 'E_HF + E_c(dRPA)'


class QuasiparticleSurface(PotentialEnergySurface):
    """E_0 -/+ eps^QP as a `PotentialEnergySurface`, for one added or removed
    electron.

    charge_change: -1 for an ionization (E^{N-1}), +1 for an attachment
        (E^{N+1}). The sign convention follows the electron count, so the
        quasiparticle energy enters with the OPPOSITE sign: removing an
        electron costs -eps_h, which is positive because eps_h is.
    screening: 'rpa' for G0W0, 'tda' for G0W0-TDA. The correlation energy E_c
        belongs to the RPA screening alone -- the Tamm-Dancoff surface is
        E_HF -/+ eps^QP with no ground-state correlation of its own, which is
        the convention the 2024 paper's Tables II and III are computed in.

    The starting point is free. A Kohn-Sham reference moves E_0 to E_HF[rho]
    and the quasiparticle energy by <p|Sigma_x - v_xc|p>, and both travel with
    their nuclear derivatives (`kohn_sham_gradient_correction`), so the force
    stays the derivative of the energy this object reports.

    numerics: the run's `Numerics`, which the force's orbital-response
    (multiplier) solve reads; a surface without one gives energies and
    refuses a force.
    """

    #: The ingredients this surface provides (`surface.INGREDIENT_DOCS`).
    INGREDIENTS = frozenset({'mean_field', 'physics', 'force_integrals'})

    def __init__(self, mol, scf_factory, charge_change=-1, screening='rpa',
                 orbital=None, numerics=None, auxbasis=None):
        if charge_change not in (-1, +1):
            raise ValueError(f'charge_change {charge_change}: -1 removes an '
                             f'electron, +1 adds one')
        if screening not in ('rpa', 'tda'):
            raise ValueError(f"screening {screening!r}: 'rpa' or 'tda'")
        self.mol0 = mol
        self._scf = scf_factory
        self.response_numerics = numerics
        # None: the exact (pq|rs); else the basis they are fitted in, as on
        # `DenseRPASurface`, the N-electron partner of the same row
        self.auxbasis = auxbasis
        self.charge_change = charge_change
        self.screening = screening
        # eps enters with the sign of the electron count change reversed.
        self.sign = -1.0 if charge_change == -1 else +1.0
        self.orbital = orbital
        mf = self._scf(mol)
        # The starting point is free -- Kohn-Sham included -- so the functional
        # is read off the mean field rather than assumed.
        self.physics_ground_state = declared_ground_state(mf, 'rpa')
        self._scf, self._hold = span_held_factory(self._scf, mf)
        # The Newton seed is the reference root, frozen: a seed carried from
        # the last evaluation makes the root at a geometry depend on the call
        # history, and from a far step it can land on a satellite.
        if orbital is None:
            self.orbital, self._seed = self._choose(mol, mf)
        else:
            self._seed = self._build(mol, mf)[3].solve_diag(orbital)[0]

    def mean_field(self, mol=None, mf=None):
        """(mol, mf): the mean field this surface evaluates on -- a gas-phase
        surface, so the factory's own; `mf` given is used as it is."""
        mol = self.mol0 if mol is None else mol
        return mol, mean_field_at(self, mol, mf)

    def scf_factory(self, mol):
        return self._scf(mol)

    def correlation_energy(self, mol, mf):
        """E_c^dRPA in Hartree at (mol, mf), the trace formula on the RPA
        block the build holds."""
        return float(self._build(mol, mf)[3].qb.e_corr())

    def _build(self, mol, mf=None):
        mf = mean_field_at(self, mol, mf)
        refuse_a_foreign_mean_field(mf, mol, 'QuasiparticleSurface')
        nocc = mol.nelectron // 2
        auxmol = auxiliary_molecule(mol, self.auxbasis)
        eri = (mo_eri(mf, mol) if auxmol is None
               else df_eri_mo(mol, auxmol, mf.mo_coeff))
        # G0W0 replaces the reference's static exchange-correlation potential by
        # the self-energy, so a Kohn-Sham starting point carries the shift
        # <p|Sigma_x - v_xc|p>. On Hartree-Fock v_xc IS Sigma_x: the shift is
        # zero analytically and round-off numerically, and it is not applied
        # there, these numbers being the oracle every cubic gate is measured
        # from.
        is_ks, _ = xc_hybrid_coeff(mf)
        return mf, eri, nocc, QPqb(mf.mo_energy, eri, nocc,
                                   screening=self.screening,
                                   delta=(static_exchange_diagonal(
                                       mf, mf.mol,
                                       np.arange(mf.mo_coeff.shape[1]),
                                       exchange='mf') if is_ks else None))

    def _choose(self, mol, mf=None):
        """(orbital, quasiparticle energy) of the lowest-energy process.

        The largest quasiparticle energy among the occupied is the easiest
        electron to remove; the smallest among the virtual is the easiest to
        add. Both are read from the QUASIPARTICLE ordering rather than the mean
        field's, because G0W0 reorders states -- on N2 the mean-field HOMO and
        the quasiparticle HOMO are different orbitals, which is the whole
        discrepancy on that row of the 2024 paper's Table II.
        """
        mf, _, nocc, qp = self._build(mol, mf)
        if self.charge_change == -1:
            w = [qp.solve_diag(p)[0] for p in range(nocc)]
            p = int(np.argmax(w))
            return p, w[p]
        hi = min(orbital_count(mf), nocc + ATTACHMENT_SEARCH)
        w = [qp.solve_diag(p)[0] for p in range(nocc, hi)]
        k = int(np.argmin(w))
        return nocc + k, w[k]

    @property
    def physics_excitation(self):
        """E^{N-/+1}: the orbital eps^QP is taken at, and which way the
        electron count moves."""
        return ChargedExcitation(int(self.orbital), self.charge_change)

    @property
    def physics(self):
        """What this surface computes: E_HF + E_c^dRPA -/+ eps^QP_p, gas phase.

        The TDA-screened surface is refused rather than declared: its E_0 is
        E_HF[rho] with E_c^dRPA = 0, which no `GroundState` names, and calling
        it kind='rpa' would let `compare_surfaces` pair it with
        `DenseRPASurface` and leave -E_c^dRPA in an adiabatic ionization.
        """
        if self.screening != 'rpa':
            raise ValueError(
                f'screening={self.screening!r} screens W in the Tamm-Dancoff '
                f'approximation, whose E_0 carries no E_c^dRPA: declaring it '
                f'on the dRPA ground state would put two functionals under one '
                f'name.')
        return SurfacePhysics(self.physics_ground_state,
                              self.physics_excitation)

    def _state(self, mol, mf=None):
        """(E, quasiparticle energy, mf, eri, nocc, qp, E_0) at `mol`."""
        mf, eri, nocc, qp = self._build(mol, mf)
        if self.screening == 'rpa':
            # E_c^dRPA enters the total energy here and nowhere else: the
            # Tamm-Dancoff surface is E_HF -/+ eps^QP and carries none.
            refuse_a_solvated_mean_field(mf, 'QuasiparticleSurface')
        w, _ = qp.solve_diag(self.orbital, w0=self._seed)
        self._log_branch(mol, qp)
        e0 = ground_state_energy(declared_ground_state(mf, 'rpa'), mf, mol,
                                 e_corr=(qp.qb.e_corr()
                                         if self.screening == 'rpa' else 0.0))
        return e0.total + self.sign * w, w, mf, eri, nocc, qp, e0

    def _log_branch(self, mol, qp):
        """Keep in `branch_log`, once per geometry, the followed root the
        largest weight left at `mol` (`QPqb.solve_diag`, warned there)."""
        log = self.__dict__.setdefault('branch_log', [])
        coords = np.asarray(mol.atom_coords(), float).tolist()
        for entry in qp.branch_log:
            entry = dict(entry, coords=coords)
            if entry not in log:
                log.append(entry)

    def total_energy(self, mol=None, mf=None):
        return lockstep(float(self._state(self.mol0 if mol is None else mol,
                                          mf)[0]))

    def quasiparticle_energy(self, mol=None, mf=None):
        """eps^QP of the surface's orbital at `mol`, in Hartree, without a
        force: on any mean field, including one a force is refused on
        (`refuse_mismatched_integrals`)."""
        return lockstep(float(self._state(self.mol0 if mol is None else mol,
                                          mf)[1]))

    @flags_in_diagnostics
    def total_gradient(self, mol=None, mf=None):
        """(dE/dR, E, diagnostics) for the N-/+1 state, fully analytic."""
        numerics = required_numerics(self.response_numerics,
                                     'QuasiparticleSurface.total_gradient')
        mol = self.mol0 if mol is None else mol
        mf = mean_field_at(self, mol, mf)
        refuse_a_solvated_mean_field(mf, 'QuasiparticleSurface', force=True)
        self.force_integrals(mol, mf)
        energy, w, mf, eri, nocc, qp, e0 = self._state(mol, mf)
        norb = orbital_count(mf)

        g_fock, g_eri, target, weight = qp_partials_with_shift(qp, self.orbital,
                                                               w)
        g_fock, g_eri = self.sign * g_fock, self.sign * g_eri
        if self.screening == 'rpa':
            # The ground-state correlation energy rides along, and the
            # quasi-boson amplitudes respond to the added or removed electron:
            # the Z vector is what carries that response into the density.
            g_fock_c, g_eri_c = rpa_partials(qp.qb, nocc, norb)
            g_fock += g_fock_c
            g_eri += g_eri_c
            add_z_contribution(qp.qb, solve_Z(qp.qb, self.sign * target),
                               nocc, norb, g_fock, g_eri)
        # The static shift reaches the root through one matrix element, so it
        # reaches the force through one orbital, with that root's own weight.
        shift = None
        if qp.delta.any():
            shift = np.zeros(norb)
            shift[self.orbital] = self.sign * weight
        y_extra, g_extra = kohn_sham_gradient_correction(mol, mf, nocc, shift)
        (g_corr,), (diag,) = correlation_gradients(
            mol, mf, [(g_fock, g_eri, y_extra)], eri_mo=eri,
            auxmol=auxiliary_molecule(mol, self.auxbasis), numerics=numerics)
        grad = mean_field_skeleton_force(mf) + g_corr + g_extra
        return lockstep((grad, float(energy), {
            'qp_energy_eV': float(w) * HARTREE_TO_EV,
            'orbital': int(self.orbital),
            'e0_terms': e0.terms,
            'stationarity': float(diag['stationarity'])}))

    def force_integrals(self, mol=None, mf=None):
        """Refuse a mean field whose integrals this surface's force cannot
        differentiate (`refuse_mismatched_integrals`), without a post-SCF
        step: what a driver checks before its first walk."""
        mol, mf = self.mean_field(mol, mf)
        refuse_mismatched_integrals(mf, mol,
                                    auxiliary_molecule(mol, self.auxbasis),
                                    'QuasiparticleSurface')

    def refreeze(self, mol, mf=None):
        """The same process with the orbital re-chosen at `mol`. mf: not
        read; the surface converges its own SCF at `mol`."""
        return QuasiparticleSurface(mol, self._scf, self.charge_change,
                                    self.screening,
                                    numerics=self.response_numerics,
                                    auxbasis=self.auxbasis)

    def identity(self):
        """None: this surface freezes nothing that its forces could be told
        apart by (`surface_identity`)."""
        return None

    def label(self):
        kind = 'E^(N-1)' if self.charge_change == -1 else 'E^(N+1)'
        method = 'G0W0' if self.screening == 'rpa' else 'G0W0-TDA'
        return f'{kind} {method}, orbital {self.orbital}'


def frozen_shifts(probe):
    """({p: shift}, record) of the orbitals of a pinned reference solve
    (`BSEqb` `probe`) whose root has pole strength QP_WINDOW_Z_MIN or less:
    no quasiparticle, so each carries its root here as a shift on its
    mean-field energy, shift = root - eps_p, at every geometry (`BSEqb`'s
    `frozen`). record: [{'orbital', 'side', 'z', 'shift_Ha'}], side
    'occupied' (an inner-valence orbital whose quasiparticle has broken up
    among satellites) or 'virtual', flagged 'qp_frozen_shift' with the two
    sides named apart. An unpinned solve keeps no such root (its
    `QPWindowMeanField`), so there is nothing to freeze."""
    frozen, record = {}, []
    for p in sorted(probe.qp_roots):
        z = float(probe.qp_z[p])
        if z <= QP_WINDOW_Z_MIN:
            frozen[int(p)] = float(probe.qp_roots[p] - probe.eps[p])
            record.append({'orbital': int(p),
                           'side': 'occupied' if p < probe.nocc else 'virtual',
                           'z': z, 'shift_Ha': frozen[int(p)]})
    if record:
        sides = '; '.join(
            f'{side} {[r["orbital"] for r in record if r["side"] == side]} '
            f'(Z {[round(r["z"], 4) for r in record if r["side"] == side]})'
            for side in ('occupied', 'virtual')
            if any(r['side'] == side for r in record))
        flag('qp_frozen_shift',
             f'dense quasi-boson BSE: orbitals with roots of pole strength at '
             f'or below {QP_WINDOW_Z_MIN} at the reference geometry, {sides}; '
             f'each carries that root as a shift on its mean-field energy and '
             f'takes no part in the Kohn-Sham pair rule', RuntimeWarning,
             stacklevel=3)
    return frozen, record


class DenseBSESurface(PotentialEnergySurface):
    """E_0 + Omega_nu(R) on the dense quasi-boson BSE@G0W0 route, E_0 the
    plasmon ground state E_HF + E_c^dRPA or the mean field's own E_KS
    (`ground`).

    variant: one of VARIANTS. state: which BSE root, by index at the reference
    geometry. The numerics' `bse.track` says how it is followed thereafter,
    as on the excited-state chain (`StateFollower.tracked_root`, the same
    rule, log and record fields): None by its index; 'overlap' by the
    transported overlap of its Casida vectors with the last geometry a walk
    accepted (`commit`); 'anchor' by the anchor rule, the state chosen at
    the first evaluation deciding where two roots cross. Within a walk held
    in a point group the followed root keeps its irrep. Followed by index,
    a walk on an upper root that meets a crossing minimises the upper of the
    two states and ends on their seam, where that energy has a kink.

    The quasiparticle set and its roots are frozen at `mol` on construction and
    pinned everywhere else, so the surface is continuous. `refreeze` rebuilds
    them and is the honest error bar on any minimum found here. The frozen
    roots are the largest-weight ones at `mol`, and every geometry
    follows each from its frozen root between the two poles that bracket it
    there, wherever they have moved (`QPqb.solve_diag` with a seed and its
    labels; the interval holding the frozen energy would land on a satellite
    once a pole drifts across it): a largest-weight root
    decided per geometry jumps branch where two roots share the weight
    (formaldehyde/cc-pVDZ orbital 22, Z 0.19: 20 mHa within 1e-3 Bohr).
    An orbital of the set with no quasiparticle at `mol` (its root's pole
    strength QP_WINDOW_Z_MIN or less) is not followed at all: it carries
    its root at `mol` as a shift on its mean-field energy, eps_p(R) +
    (root - eps_p)(mol), and takes no part in the Kohn-Sham pair rule
    (`qp_frozen_shift`, flagged 'qp_frozen_shift'; `BSEqb`'s `frozen`, the
    pinned set's form of its mean-field energy for such an orbital). A
    root with no quasiparticle lives among satellites of comparable weight,
    and the one followed changes branch wherever two poles cross near it
    (HNO/def2-TZVPP's virtuals above 3 Ha, Z 0.03 to 0.07: Omega steps of
    1e-8 Ha within 2e-3 Bohr).
    Two such orbitals on one side of the gap that come within the pair
    rule's Delta2 of each other in the mean field carry the switch-weighted
    mean of their shifts (`qp_frozen_blend`, flagged
    'qp_frozen_shift_blended'): with a shift each, the energy would turn
    with the pair's rotation where two of them nearly cross (cyanogen's
    virtuals 106/107 bent 5e-3 Bohr off the axis: Kohn-Sham gap 3e-9 Ha).

    qp_mode (`QB_QP_MODES`): 'diagonal' every orbital of the set on its
    own root, nothing between them; 'A_sw' and 'full' each orbital on its
    own root and the couplings between them at the mean-field mid-gap mu
    (Kotani's mode B) on the exact poles (`quasi_boson_hamiltonian`), the
    orbitals that take couplings decided at `mol` and frozen with the set
    (`qp_coupled`; `qp_dropped` the ones whose root has pole strength
    outside (0, 1] there). The force diagnostics and
    `qp_hamiltonian_record` name the mode.

    qp_ks_block: the Kohn-Sham pair rule's (Delta1, Delta2) in Ha
    (QP_KS_BLOCK_SWITCH, `qp_ks_block`), None for none: in 'A_sw' and
    'full' a coupled pair whose Kohn-Sham gap is below Delta2 is taken at one
    energy (`qp_ks_block_pairs` each evaluation); 'diagonal' flags such a
    pair of its set ('qp_diagonal_ks_near_degenerate',
    `qp_ks_diagonal_pairs`). A constant like the switch's: this route reads
    no quasiparticle numerics.
    """

    #: The ingredients this surface provides (`surface.INGREDIENT_DOCS`).
    INGREDIENTS = frozenset({'diagnostics', 'excitation', 'excited_states',
                             'force_integrals', 'hessian', 'mean_field',
                             'physics', 'qp_set', 'spin'})

    #: The root index (`surface.root_attribute`).
    ROOT_ATTR = 'state'

    def __init__(self, mol, variant='BSE@GW', state=0, qp_orbs=None,
                 filter_z=False, scf=None, auxbasis=None, eri_blocks=False,
                 spin='singlet', numerics=None, ground='rpa',
                 qp_mode='diagonal', qp_ks_block=QP_KS_BLOCK_SWITCH):
        """eri_blocks: build only the MO blocks the energy needs.

        The full (pq|rs) is nao^4, which is what puts the letter's own basis
        out of reach on a workstation. The energy touches (ia|jb), (ij|ab) and
        (pq|ia) alone, about a factor nao^2 / (nocc * nvirt) smaller. Energies
        only: gradients need the whole tensor and refuse.

        filter_z: True drops from the set the orbitals whose root has a pole
        strength at or below QP_WINDOW_Z_MIN at `mol` (warned and flagged);
        False, the default, keeps the whole window with every root.

        numerics: the run's `Numerics`, which the forces' orbital-response
        (multiplier) solve reads; a surface without one gives energies and
        refuses a force.

        ground: the E_0 under the excitation (`GROUND_KINDS`). 'rpa' is
        E_HF[rho] + E_c^dRPA (letter Eq. 15); 'dft' is the mean field's own
        energy E_KS, whose force is the mean field's own beside the
        excitation's (`excitation_gradient`), with no plasmon ground state
        and no amplitude multiplier for it.
        """
        if ground not in GROUND_KINDS:
            raise ValueError(f'ground={ground!r}: one of {GROUND_KINDS}')
        if qp_mode not in QB_QP_MODES:
            raise ValueError(f'qp_mode={qp_mode!r}: one of {QB_QP_MODES}')
        if qp_ks_block is not None:
            qp_ks_block = tuple(float(x) for x in qp_ks_block)
            if not (len(qp_ks_block) == 2
                    and 0.0 <= qp_ks_block[0] < qp_ks_block[1]):
                raise ValueError(f'qp_ks_block={qp_ks_block!r}: None or '
                                 f'(Delta1, Delta2) in Ha, 0 <= Delta1 < '
                                 f'Delta2')
        self.ground = ground
        self.qp_mode = qp_mode
        self.qp_ks_block = qp_ks_block
        self.qp_ks_block_pairs = None
        self.qp_ks_diagonal_pairs = None
        self.eri_blocks = eri_blocks
        self.response_numerics = numerics
        self.mol0 = mol
        self.variant = variant
        # Kappa weights the bare exchange alone; the screening and the
        # quasiparticle set are spin-independent, so a triplet surface differs
        # from its singlet only in the BSE kernel and reuses everything above.
        self.spin = spin
        self.state = state
        self.filter_z = filter_z
        # the following of the state (`StateFollower`), as on the chain:
        # the last committed state and the first, each (mol, mo_coeff, X, Y),
        # the state matched at each geometry evaluated until one is committed,
        # and the log of every match with where it was made
        self.track = None if numerics is None else numerics.bse.track
        self.nocc = mol.nelectron // 2
        self.followed = None
        self.anchor = None
        self.anchor_follow = None
        self.evaluations = GeometryCache()
        self.follow_log = []
        self.follow_coords = []
        self.selection_owner = object()
        self.follower = StateFollower(self)
        # The starting point is free here too, the letter's second one being
        # Kohn-Sham. A Kohn-Sham reference moves E_0 to E_HF[rho], which
        # `_solve` repairs, and puts <p|Sigma_x - v_xc|p> on every solved
        # orbital: a BSE root reads that shift through every orbital of the
        # quasiparticle set at once, each at its weight in the root
        # (`_omega_partials`), and both terms carry their nuclear derivatives.
        self._scf = scf or tight_rhf
        self.auxbasis = auxbasis
        cfg = VARIANTS[variant]
        self.screening = cfg['screening']
        self.bse_tda = cfg['bse_tda']
        self._qp_orbs_in = qp_orbs
        mf = self.scf_factory(mol)
        # The starting point is free here -- Kohn-Sham included -- so the
        # functional is read off the mean field rather than assumed.
        self.physics_ground_state = declared_ground_state(mf, ground)
        self._scf, self._hold = span_held_factory(self._scf, mf)
        self.n_orbitals = orbital_count(mf)
        nocc = mol.nelectron // 2
        eri = self._eri(mol, mf)
        window = (qp_window(mol, orbital_count(mf), nocc) if qp_orbs is None
                  else list(qp_orbs))
        # ONE plain Z > 0.5 solve decides the set; everything downstream pins
        # it. filter_z=False keeps the whole window instead, which is what the
        # cubic chain does and what a like-for-like route comparison needs.
        probe = BSEqb(mf, eri, nocc, screening=self.screening,
                      bse_tda=self.bse_tda, qp_orbs=window,
                      pinned=not filter_z, delta=self.xc_shift(mf),
                      spin=spin)
        self.qp_set = sorted(probe.qp_roots)
        # The reference roots, followed elsewhere between the poles that
        # bracket them here.
        self.seeds = dict(probe.qp_roots)
        self.seed_labels = dict(probe.qp_labels)
        self.qp_z = dict(probe.qp_z)
        # the orbitals that take couplings, decided here and frozen: each
        # whose root has pole strength in (0, 1] here (`viable_orbitals`)
        # the orbitals with no quasiparticle here, each decided once: the
        # root here as a shift on the mean-field energy (`frozen_shifts`)
        self.qp_frozen, self.qp_frozen_shift = frozen_shifts(probe)
        self.qp_frozen_blend_record = None
        self.qp_coupled, self.qp_dropped = (), []
        if qp_mode != 'diagonal':
            self.qp_coupled, self.qp_dropped = viable_orbitals(
                sorted(probe.qp_roots), probe.qp_z)

    @property
    def physics_excitation(self):
        """The `Excitation` this surface's variant and settings mean.

        The two TDA-SCREENED variants are refused rather than declared: the
        declaration's `screening` names how W was built and knows dRPA only, so
        calling 'BSE@GWtda' an RPA-screened state would put two different
        kernels under one name. Their E_0 is still the same functional with
        E_c^dRPA = 0 (letter Eq. 19), which is why `physics_ground_state` does
        not refuse them.
        """
        if self.screening != 'rpa':
            raise ValueError(
                f'variant={self.variant!r} screens W in the Tamm-Dancoff '
                f'approximation, and `Excitation.screening` names dRPA only: '
                f'declaring one for the other would put two kernels under one '
                f'name.')
        return Excitation(spin=self.spin, root=self.state + 1,
                          kernel='bse-tda' if self.bse_tda else 'bse')

    @property
    def physics(self):
        """What this surface computes: E_HF + E_c^dRPA + Omega_nu, gas phase.

        `refuse_a_solvated_mean_field` guards the ground state, so the
        environment is never anything but `SurfacePhysics`'s default.
        """
        return SurfacePhysics(self.physics_ground_state,
                              self.physics_excitation)

    def xc_shift(self, mf):
        """<p|Sigma_x - v_xc|p>, the static shift a Kohn-Sham reference needs.

        Zero on Hartree-Fock to round-off, where v_xc IS Sigma_x, so this is
        safe to apply unconditionally: the HF route stays what it was. It is
        production's own function, the one the cubic chain differentiates, so
        both routes mean the same thing by it.
        """
        return static_exchange_diagonal(mf, mf.mol,
                                        np.arange(mf.mo_coeff.shape[1]),
                                        exchange='mf')

    def _eri(self, mol, mf):
        """(pq|rs), exact or through the same auxiliary basis the cubic route
        fits in -- the RI step of the dense-vs-cubic decomposition.

        With eri_blocks the same integrals come back as the three blocks the
        energy needs, which is the same numbers without the nao^4 array.
        """
        auxmol = self._auxmol(mol)
        if self.eri_blocks or (auxmol is not None
                               and xc_hybrid_coeff(mf)[0]):
            # fitted on a Kohn-Sham reference: the blocks and their factors,
            # which the force contracts in place of the full tensor
            return MOEriBlocks.from_mol(mol, mf.mo_coeff,
                                        mol.nelectron // 2, auxmol=auxmol)
        if auxmol is None:
            return mo_eri(mf, mol)
        return df_eri_mo(mol, auxmol, mf.mo_coeff)

    def mean_field(self, mol=None, mf=None):
        """(mol, mf): the mean field this surface evaluates on -- a gas-phase
        surface, so the factory's own; `mf` given is used as it is."""
        mol = self.mol0 if mol is None else mol
        return mol, mean_field_at(self, mol, mf)

    def excited_states(self, mol=None, mf=None):
        """(omega, X, Y, nocc): every root the dense BSE solved at `mol` (the
        `excited_states` ingredient of `src.gradients.surface`)."""
        mol, mf = self.mean_field(mol, mf)
        solved = self._solve(mol, mf)[0]
        return solved.Omega, solved.X, solved.Y, mol.nelectron // 2

    def scf_factory(self, mol):
        return self._scf(mol)

    def _e0(self, mol, mf, b):
        """The plasmon ground state this excitation sits on, with its terms.

        E_0 is E_HF + E_c^dRPA, and `mf.e_tot` is E_HF only on a Hartree-Fock
        reference: on a Kohn-Sham one the exchange is not the exact one and the
        correlation inside E_xc would be counted a second time by E_c^dRPA.
        The repair is identically zero on Hartree-Fock, so that route is
        bit-unchanged.

        Under TDA screening the plasmon formula's correlation vanishes (letter
        Eq. 19), so E_c^dRPA is zero and the two screening variants sit on
        different ground states.
        """
        if self.ground == 'dft':
            return ground_state_energy(declared_ground_state(mf, 'dft'), mf,
                                       mol)
        return ground_state_energy(
            declared_ground_state(mf, 'rpa'), mf, mol,
            e_corr=b.qp.qb.e_corr() if self.screening == 'rpa' else 0.0)

    def correlation_energy(self, mol, mf):
        """E_c^dRPA in Hartree at (mol, mf), the trace formula on the
        quasi-boson block the solve holds."""
        return float(self._solve(mol, mf)[0].qp.qb.e_corr())

    def _solve(self, mol, mf):
        refuse_a_foreign_mean_field(mf, mol, 'DenseBSESurface')
        nocc = mol.nelectron // 2
        with stage(None, 't_factors'):
            eri = self._eri(mol, mf)
        # the largest-weight roots decided at the reference, followed; BSEqb
        # clocks its roots ('t_qp') and its Casida step ('t_casida')
        blend = self._frozen_blend(mf, nocc)
        b = BSEqb(mf, eri, nocc, screening=self.screening, bse_tda=self.bse_tda,
                  qp_orbs=self.qp_set, pinned=True, seeds=self.seeds,
                  seed_labels=self.seed_labels,
                  frozen=self.qp_frozen if blend is None else blend.shifts,
                  delta=self.xc_shift(mf), spin=self.spin,
                  qp_coupling=self._coupling(mf))
        b.qp_frozen_blend = blend
        self.qp_frozen_blend_record = None if blend is None else blend.record()
        if b.qp_coupling is not None:
            self.qp_hamiltonian_record = b.qp_coupling.record()
            # the Kohn-Sham near-degenerate pairs taken at one energy
            self.qp_ks_block_pairs = b.qp_coupling.ks_pairs
        else:
            # no off-diagonal element: a Kohn-Sham near-degenerate pair of
            # the set is where the diagonal scheme is not invariant
            self.qp_ks_diagonal_pairs = [
                {'pair': [p, q], 'ks_gap_Ha': g}
                for p, q, g in flag_diagonal_near_degenerate(
                    b.eps, sorted(b.qp_roots), nocc, QP_KS_BLOCK_SWITCH[1])]
        return b, eri, nocc, orbital_count(mf), self._e0(mol, mf, b).total

    def total_energy(self, mol=None, mf=None):
        """E_0 + Omega_nu. E_0 carries E_c^dRPA under RPA screening, so a
        continuum is refused there and not on `excitation`, which
        reports Omega alone."""
        mol = mol or self.mol0
        mf = mean_field_at(self, mol, mf)
        if self.screening == 'rpa' and self.ground == 'rpa':
            refuse_a_solvated_mean_field(mf, 'DenseBSESurface')
        b, _, _, _, e0 = self._solve(mol, mf)
        return lockstep(e0 + float(b.Omega[self.root_at(mol, mf, b)]))

    def excitation(self, mol=None, mf=None):
        """Omega_nu alone, without a force.

        Omega carries no E_c, so a continuum is not refused here, while the
        force on it is (`excitation_gradient`).
        """
        mol = mol or self.mol0
        mf = mean_field_at(self, mol, mf)
        b, _, _, _, _ = self._solve(mol, mf)
        return lockstep(float(b.Omega[self.root_at(mol, mf, b)]))

    @flags_in_diagnostics
    def excitation_gradient(self, mol=None, mf=None):
        """(dOmega/dR, Omega, diagnostics) -- the excitation energy alone.

        The quantity to compare against `ExcitedStateChain.excitation_gradient`:
        Omega carries no E_HF and no E_c, so the two routes mean the same thing
        by it, which is not true of their total energies.

        On a Kohn-Sham `mf` the static shift <p|Sigma_x - v_xc|p> each
        solved orbital carries travels with its own derivative
        (`_omega_partials`); E_0's terms are not here.
        """
        numerics = required_numerics(self.response_numerics,
                                     'DenseBSESurface.excitation_gradient')
        mol = mol or self.mol0
        mf = mean_field_at(self, mol, mf)
        grad, omega, diagnostics, _ = self._omega_force(mol, mf, numerics)
        return lockstep((grad, omega, diagnostics))

    def _omega_force(self, mol, mf, numerics):
        """(dOmega/dR, Omega, diagnostics, the solve's tuple) at (mol, mf):
        the excitation alone, its static shift's terms included and E_0's
        none."""
        refuse_a_solvated_mean_field(mf, 'DenseBSESurface', force=True)
        self.force_integrals(mol, mf)
        solved = self._solve(mol, mf)
        b, eri, nocc, norb, _ = solved
        root = self.root_at(mol, mf, b)
        thin = (isinstance(eri, MOEriBlocks) and eri.dense is None
                and eri.factors is not None)
        with stage(None, 'excitation_gradient'):
            with stage(None, 't_bse_backward'):
                gF, G4, tg, shift = self._omega_partials(b, mf, root, thin)
            if self.screening == 'rpa':
                with stage(None, 't_screening_backward'):
                    add_z_contribution(b.qp.qb, solve_Z(b.qp.qb, tg), nocc,
                                       norb, gF, G4)
            target, g_extra = (gF, G4), 0.0
            if shift is not None:
                # Omega alone: the shift's terms, not E_0's double counting
                with stage(None, 't_xc_chain'):
                    target += (qp_xc_correction_Y(mf, shift, nocc),)
                    g_extra = qp_xc_correction_skeleton(mf, shift, nocc,
                                                        numerics=numerics)
            aux = self._auxmol(mol)
            with stage(None, 't_orbital'):
                Gs, diags = correlation_gradients(mol, mf, [target],
                                                  eri_mo=eri, auxmol=aux,
                                                  numerics=numerics)
        omega = float(b.Omega[root])
        return Gs[0] + g_extra, omega, {
            'omega': omega, 'root': int(root), 'stationarity': float(diags[0]['stationarity']),
            'n_qp': len(self.qp_set), 'qp_frozen_shift': self.qp_frozen_shift,
            **self._mode_record()}, solved

    def _mode_record(self):
        """{'qp_mode', 'qp_offdiagonal_at', 'qp_ks_block',
        'qp_frozen_shift_blended'}: the
        quasiparticle treatment, for the diagnostics, in the chain's words:
        'qp_offdiagonal_at' 'mu' (the couplings at the mean-field mid-gap)
        and 'qp_ks_block' the pair rule's [Delta1, Delta2] (None without it)
        in the coupled modes, both None in the diagonal mode;
        'qp_frozen_shift_blended' the last evaluation's blended frozen pairs
        (`qp_frozen_blend`), None where none."""
        coupled = self.qp_mode != 'diagonal'
        return {'qp_mode': self.qp_mode,
                'qp_offdiagonal_at': QP_OFFDIAGONAL_AT if coupled else None,
                'qp_ks_block': (list(self.qp_ks_block)
                                if coupled and self.qp_ks_block is not None
                                else None),
                'qp_frozen_shift_blended': self.qp_frozen_blend_record}

    def _coupling(self, mf):
        """This evaluation's quasiparticle Hamiltonian (`QBHamiltonian`), or
        None in the diagonal mode. Its static block <p|Sigma_x - v_xc|q> is
        the mean field's on a Kohn-Sham reference and absent on Hartree-Fock,
        where it is round-off, as the diagonal shift's derivative is."""
        if self.qp_mode == 'diagonal':
            return None
        return QBHamiltonian(self.qp_mode, self.qp_coupled,
                             static=self._static(mf),
                             ks_block=self.qp_ks_block,
                             frozen=self.qp_frozen)

    def _frozen_blend(self, mf, nocc):
        """This geometry's `FrozenShiftBlend` of the frozen orbitals'
        shifts, or None where no two of them are near-degenerate in the mean
        field (or the pair rule is off): the reference's shifts as they are."""
        if not self.qp_frozen or self.qp_ks_block is None:
            return None
        blend = FrozenShiftBlend(mf.mo_energy, self.qp_frozen, nocc,
                                 self.qp_ks_block)
        if not blend.active:
            return None
        blend.flag()
        return blend

    @staticmethod
    def _static(mf):
        """<p|Sigma_x - v_xc|q> over every orbital on a Kohn-Sham `mf`,
        None on Hartree-Fock."""
        if not xc_hybrid_coeff(mf)[0]:
            return None
        return qp_xc_correction_matrix(mf, range(mf.mo_coeff.shape[1]))

    def _auxmol(self, mol):
        """The auxiliary basis on THIS geometry (`auxiliary_molecule`)."""
        return auxiliary_molecule(mol, self.auxbasis)

    def force_integrals(self, mol=None, mf=None):
        """Refuse a mean field whose integrals this surface's force cannot
        differentiate (`refuse_mismatched_integrals`), without a post-SCF
        step: what a driver checks before its first walk."""
        mol = mol or self.mol0
        mf = mean_field_at(self, mol, mf)
        refuse_mismatched_integrals(mf, mol, self._auxmol(mol),
                                    'DenseBSESurface')

    @flags_in_diagnostics
    def total_gradient(self, mol=None, mf=None):
        numerics = required_numerics(self.response_numerics,
                                     'DenseBSESurface.total_gradient')
        mol = mol or self.mol0
        mf = mean_field_at(self, mol, mf)
        if self.ground == 'dft':
            # E_KS is variational in the orbitals: its force is the mean
            # field's own, and the excitation carries everything else
            g_omega, omega, diagnostics, solved = self._omega_force(
                mol, mf, numerics)
            e0 = self._e0(mol, mf, solved[0])
            with stage(None, 'mean_field_force'):
                g_mf = mean_field_skeleton_force(mf)
            return lockstep((g_mf + g_omega,
                             e0.total + omega,
                             dict(diagnostics, e0=e0.total,
                                  e0_terms=e0.terms)))
        refuse_a_solvated_mean_field(mf, 'DenseBSESurface', force=True)
        self.force_integrals(mol, mf)
        b, eri, nocc, norb, e0 = self._solve(mol, mf)
        root = self.root_at(mol, mf, b)
        gF, G4, tg, shift = self._omega_partials(b, mf, root)
        if self.screening == 'rpa':
            gFd, G4d = rpa_partials(b.qp.qb, nocc, norb)
            gF += gFd
            G4 += G4d
            Zm = solve_Z(b.qp.qb, tg)
            add_z_contribution(b.qp.qb, Zm, nocc, norb, gF, G4)
        target, g_extra = (gF, G4), 0.0
        if shift is not None:
            # E_0 = E_HF[rho] and the shift, each with its own derivative
            y_extra, g_extra = kohn_sham_gradient_correction(mol, mf, nocc,
                                                             shift)
            target += (y_extra,)
        Gs, diags = correlation_gradients(mol, mf, [target], eri_mo=eri,
                                          auxmol=self._auxmol(mol),
                                          numerics=numerics)
        omega = float(b.Omega[root])
        return lockstep((mean_field_skeleton_force(mf) + Gs[0] + g_extra,
                         e0 + omega,
                         {'omega': omega, 'root': int(root), 'e0': e0,
                          'e0_terms': self._e0(mol, mf, b).terms,
                          'stationarity': float(diags[0]['stationarity']),
                          'n_qp': len(self.qp_set),
                          'qp_frozen_shift': self.qp_frozen_shift,
                          **self._mode_record()}))

    @flags_in_diagnostics
    def hessian(self, mol=None, mf=None):
        """(d2E/dR dR as (natm, natm, 3, 3), E, diagnostics), fully analytic:
        the mean field's own Hessian plus the correlation's
        (`hessian_engine.correlation_hessian`) on Omega_state's partials, with
        E_c^dRPA's beside them under RPA screening and ground 'rpa'.

        Omega's target tangent is `quasi_boson_tangent.OmegaTangent`; its
        quasiparticle roots are defined on the canonical orbitals, so its
        orbital tangents are the canonical ones (`MOTangents.canonical`),
        and the mean field's Hessian keeps its own.

        A Hartree-Fock or Kohn-Sham reference (LDA, GGA, hybrids),
        exact or fitted integrals, every qp_mode: the diagonal one, and the
        quasiparticle Hamiltonian of 'A_sw' and 'full' (mode B with the
        Kohn-Sham pair rule and its pole gate) through
        `quasi_boson_hamiltonian_tangent.OmegaHamiltonianTangent`. On
        Kohn-Sham the correlation Hessian is `kohn_sham_correlation_hessian`,
        which carries the moving grid, the exact-exchange double counting of
        ground 'rpa' and the static shift <p|Sigma_x - v_xc|q> with its
        weights' tangent. A solvated mean field, a degenerate root and a
        degenerate orbital pair are refused, each with its reason."""
        what = 'DenseBSESurface.hessian'
        mol, mf, numerics, parts = self._hessian_parts(mol, mf, what)
        tangents = parts['tangents'].canonical(what)
        if parts['shift_weights'] is None:
            h_corr = correlation_hessian(
                mol, mf, parts['gammaF'], parts['Gamma4'], parts['tangent'],
                parts['eri'], numerics=numerics, tangents=tangents,
                fit=parts['fit'])
        else:
            nocc = mol.nelectron // 2
            double_counting = self.ground == 'rpa'
            y_extra = qp_xc_correction_Y(mf, parts['shift_weights'], nocc)
            if double_counting:
                y_extra = y_extra + exx_double_counting_Y(mf, nocc)
            h_corr = kohn_sham_correlation_hessian(
                mol, mf, parts['gammaF'], parts['Gamma4'], parts['tangent'],
                parts['eri'], y_extra, numerics=numerics, tangents=tangents,
                fit=parts['fit'], shift_weights=parts['shift_weights'],
                double_counting=double_counting)
        h_mf = mean_field_hessian(mf, parts['tangents'])
        return lockstep((h_mf + h_corr, parts['energy'], parts['record']))

    def hessian_vectors(self, vectors, mol=None, mf=None):
        """(H v as (3 natm, k), E, diagnostics): the Hessian of `hessian`
        applied to k nuclear directions, the columns of `vectors` (Cartesian,
        atom-major). The correlation's tangents, multiplier solves and
        target tangents are taken along each direction alone
        (`hessian_engine.correlation_hessian_vectors`); the mean field's
        Hessian and the fixed-density second derivatives are whole."""
        # the flags the call raises join its diagnostics, as a force's do
        return flags_in_diagnostics(
            lambda surface, at, held: surface._hessian_vectors(vectors, at,
                                                               held))(
            self, mol, mf)

    def _hessian_vectors(self, vectors, mol, mf):
        what = 'DenseBSESurface.hessian_vectors'
        mol = mol or self.mol0
        mf = mean_field_at(self, mol, mf)
        if xc_hybrid_coeff(mf)[0]:
            raise NotImplementedError(
                f'{what}: a Kohn-Sham reference has no Hessian-vector product '
                f'on this route; take the whole Hessian (`hessian`)')
        mol, mf, numerics, parts = self._hessian_parts(mol, mf, what)
        vectors = np.asarray(vectors, float)
        hv = correlation_hessian_vectors(
            mol, mf, parts['gammaF'], parts['Gamma4'], parts['tangent'],
            parts['eri'], vectors, numerics=numerics,
            tangents=parts['tangents'].canonical(what), fit=parts['fit'])
        natm = mol.natm
        h_mf = mean_field_hessian(mf, parts['tangents']).transpose(
            0, 2, 1, 3).reshape(3 * natm, 3 * natm)
        return lockstep((h_mf @ vectors + hv, parts['energy'],
                         parts['record']))

    def _hessian_parts(self, mol, mf, what):
        """(mol, mf, numerics, parts): what `hessian` and `hessian_vectors`
        share -- the refusals, the solve, the target's partials and their
        tangent, the mean field's orbital tangents."""
        numerics = required_numerics(self.response_numerics, what)
        mol = mol or self.mol0
        mf = mean_field_at(self, mol, mf)
        refuse_a_solvated_mean_field(mf, what, force=True)
        if self.ground == 'rpa':
            refuse_dispersion_under_rpa(mf, what)
        self.force_integrals(mol, mf)
        refuse_unsupported_mean_field(mf, what)
        refuse_oversized(mol, what)
        if self.eri_blocks:
            raise NotImplementedError(f'{what}: needs the full (pq|rs), not '
                                      f'eri_blocks')
        b, eri, nocc, norb, e0 = self._solve(mol, mf)
        auxmol = self._auxmol(mol)
        if not isinstance(eri, np.ndarray):
            # fitted on a Kohn-Sham reference the solve held the blocks; the
            # tangent reads the same numbers as one tensor
            eri = df_eri_mo(mol, auxmol, mf.mo_coeff)
        root = self.root_at(mol, mf, b)
        omega = (OmegaTangent(b, root, eri) if b.qp_coupling is None
                 else OmegaHamiltonianTangent(b, root, eri))
        ks = bool(xc_hybrid_coeff(mf)[0])
        if ks:
            gammaF, Gamma4, shift_weights = omega.partials_with_shift()
        else:
            gammaF, Gamma4 = omega.partials()
            shift_weights = None
        with_ec = self.ground == 'rpa' and self.screening == 'rpa'
        qb = b.qp.qb
        if with_ec:
            gF_c, G4_c = rpa_partials(qb, nocc, norb)
            gammaF = gammaF + gF_c
            Gamma4 = Gamma4 + G4_c

        def tangent(dF, deri, ddelta=None):
            if ddelta is None:
                dgF, dG4 = omega.tangent(dF, deri)
            else:
                dgF, dG4, dw = omega.tangent_with_shift(dF, deri, ddelta)
            if with_ec:
                dA, dB = rpa_ab(dF, deri, nocc)
                tF, t4 = rpa_partials_tangent(qb, dA, dB, nocc, norb)
                dgF, dG4 = dgF + tF, dG4 + t4
            return (dgF, dG4) if ddelta is None else (dgF, dG4, dw)

        fit = None if auxmol is None else FittedIntegrals(mol, auxmol)
        value = float(b.Omega[root])
        return mol, mf, numerics, {
            'gammaF': gammaF, 'Gamma4': Gamma4, 'tangent': tangent,
            'shift_weights': shift_weights, 'eri': eri, 'fit': fit,
            'tangents': MOTangents(mf, eri, numerics, fit=fit),
            'energy': e0 + value,
            'record': {'omega': value, 'root': int(root), 'e0': e0,
                       'root_gap': omega.root_gap,
                       'n_qp': len(self.qp_set),
                       'qp_frozen_shift': self.qp_frozen_shift,
                       **self._mode_record()}}

    def _omega_partials(self, b, mf, root, thin=False):
        """(gammaF, Gamma4, t_grad, shift weights) of Omega_root; the weights
        are None on Hartree-Fock, where the shift is round-off and the
        (F, ERI, t) partials are the whole derivative. thin: Gamma4 held as
        its blocks (`OVGamma4`)."""
        if not xc_hybrid_coeff(mf)[0]:
            return b.partials(root, thin=thin) + (None,)
        return b.partials_with_shift(root, thin=thin)

    def root_at(self, mol, mf, b):
        """The root of the solve `b` at (mol, mf) that is the state this
        surface follows: `state` followed by index, else the one
        `StateFollower.tracked_root` matches (every root is solved here, so
        there is no wider solve to fall back on), decided once per geometry
        and mean field."""
        if self.track is None:
            return self.state
        held = self.follower.held(mol, mf)
        if held is not None and 'qb_root' in held.__dict__:
            return held.qb_root
        solution = CasidaSolution(np.asarray(b.Omega, float),
                                  np.asarray(b.X, float),
                                  np.asarray(b.Y, float), {})
        root = self.follower.tracked_root(mol, mf, None, solution,
                                          widen=False)[0]
        self.follower.held(mol, mf).qb_root = int(root)
        return int(root)

    def commit(self, mol):
        """A walk accepted `mol`: the state matched there is what every later
        geometry is matched against (`StateFollower.commit`)."""
        return self.follower.commit(mol)

    def following(self):
        """(followed, anchor) a surface rebuilt from this one follows on from
        (`StateFollower.following`), None when it follows by index or
        nothing is committed yet."""
        return self.follower.following()

    def diagnostics(self, mol, mf=None, posteriori=False):
        """This surface's bookkeeping of its state at `mol`, the record fields
        beside the energies (`diagnostics.chain_diagnostics`)."""
        return chain_diagnostics(self, mol, mf, posteriori)

    def refreeze(self, mol, mf=None):
        """The same surface with the quasiparticle set rebuilt at `mol`
        (mf: not read; the surface converges its own SCF at `mol`).

        EVERY constructor setting travels. A refreeze that dropped one would
        change which functional the walk is on halfway through it: without
        `spin` a triplet comes back a singlet, 0.75 eV below itself on water,
        and without `eri_blocks` a surface that fits in memory rebuilds the
        full nao^4 tensor at the next geometry. The largest-weight roots are
        decided again at `mol`, the branch the walk follows from there.
        """
        rebuilt = DenseBSESurface(mol, self.variant, self.state,
                                  qp_orbs=self._qp_orbs_in,
                                  filter_z=self.filter_z, scf=self._scf,
                                  auxbasis=self.auxbasis,
                                  eri_blocks=self.eri_blocks, spin=self.spin,
                                  numerics=self.response_numerics,
                                  ground=self.ground, qp_mode=self.qp_mode,
                                  qp_ks_block=self.qp_ks_block)
        # the followed state, not its index: the rebuilt surface's first
        # evaluation matches this one's committed state by overlap
        if self.following() is not None:
            rebuilt.follower.hand_over(self.following())
        return rebuilt

    def identity(self):
        """What a force of this surface is a force of (`surface_identity`):
        its declaration and the discrete conventions it froze at
        construction -- the quasiparticle set and the pole labels each root
        is followed between, the orbitals carrying a frozen shift, the
        orbitals that take couplings and those dropped from them. The
        frozen roots' values are left out: they are the reference's, and a
        surface rebuilt at the same geometry may differ in their last bits
        without being another surface."""
        numerics = self.response_numerics
        return {'class': f'{type(self).__module__}:{type(self).__qualname__}',
                'variant': self.variant, 'state': int(self.state),
                'spin': self.spin, 'ground': self.ground,
                'qp_mode': self.qp_mode,
                'qp_ks_block': (None if self.qp_ks_block is None
                                else list(self.qp_ks_block)),
                'filter_z': bool(self.filter_z), 'auxbasis': self.auxbasis,
                'numerics': None if numerics is None else numerics.identity(),
                'qp_set': [int(p) for p in self.qp_set],
                'seed_labels': [[int(p), _plain(self.seed_labels[p])]
                                for p in sorted(self.seed_labels)],
                'qp_frozen': sorted(int(p) for p in self.qp_frozen),
                'qp_coupled': [int(p) for p in self.qp_coupled],
                'qp_dropped': sorted(int(d['orbital'])
                                     for d in self.qp_dropped)}

    def label(self):
        return f'{self.variant}[S{self.state + 1}]'


def _plain(value):
    """A pole label (an index, a tuple of them, None) as plain Python ints
    and lists, for a record."""
    if value is None:
        return None
    if isinstance(value, (tuple, list, np.ndarray)):
        return [_plain(v) for v in value]
    return int(value)
