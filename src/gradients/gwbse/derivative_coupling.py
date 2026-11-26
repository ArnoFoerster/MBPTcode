"""Derivative couplings d_mn = <Psi_m | d/dR Psi_n> between two BSE roots.

The reference is `src.properties.nonadiabatic.derivative_couplings`, which
differences overlaps of the Casida vectors at displaced geometries and costs
6 natm + 1 GW-BSE solves. This route costs ONE GW-BSE solve.

TWO TERMS, AND NEITHER IS OPTIONAL. With
|Psi_n> = sum_ia X^n_ia(R) |Phi_ia(R)> + Y-part, the nuclear derivative hits the
amplitudes and the configurations separately:

    d_mn = <m| dH/dR |n> / (Omega_n - Omega_m)      amplitudes
         + sum_pq gamma^mn_pq A_pq                  configurations

with A_pq = <phi_p | d phi_q / dR>. Ou, Bellchambers, Furche and Subotnik
(J. Chem. Phys. 142, 064114 (2015)) reach the same split. The first term is the
excitation gradient's own reverse chain seeded with an interstate element
instead of a diagonal one, so the orbital relaxation and the Pulay terms arrive
with it (an excited-state chain's `interstate_gradient`).

THE TWO TERMS SHARE A GAUGE AND IT IS THE CANONICAL ONE. Neither is separately
invariant under an occupied-occupied or virtual-virtual rotation -- <m|dH|n> is
the derivative of a quantity that is identically zero, and what it measures is
how the orbital basis moves. The chain leaves the quasiparticle block DIAGONAL,
which is the canonical condition, so A must be the canonical derivative overlap
and not the symmetric-gauge one. The difference is not small: near-degenerate
virtuals rotate through each other at a rate 1/(eps_a - eps_b), and the
symmetric-gauge form can leave the majority of the coupling on the table.

NO DISPLACED SOLVE ANYWHERE. Writing A = A^sym + kappa with A^sym the
symmetric-gauge part, the canonical condition gives, for p != q inside one
block,

    kappa_pq = [ dF_pq - eps_q dS_pq ] / (eps_q - eps_p) + dS_pq / 2

with dF and dS the derivatives in the FIXED reference MO basis. Contracting
gamma with that turns every energy denominator into a FIXED weight, so the
assembled term carries no 1/(eps_q - eps_p) at all: what multiplies it is dF,
which vanishes with it. The density response inside dF then meets a fixed
matrix, so ONE Z-vector replaces the 3 natm coupled-perturbed solves the
nuclear perturbations would each need. `configuration_coupling` has the
assembly.

A DEGENERATE ORBITAL PAIR HAS NO CANONICAL ROTATION. Two orbitals within
COUPLING_DEGENERACY_TOL (a symmetric molecule's degenerate pair, split by the
XC grid alone) would put numerical noise over numerical noise into kappa and
into the multiplier the amplitude term solves. Both terms hold such a pair's
rotation at zero instead (`orbital_coupling.coupling_degenerate_pairs`): the
interstate element's multiplier solve keeps its Lambda at zero and the
configuration term moves it with A^sym. Its Fock element is then not held at
zero, and the amplitude term takes the adjoint on it, a quasiparticle-
Hamiltonian group's Lambda (`ReversePass._fock_partial`). The self-energy's
and the screening's dependence on that element is not carried. It vanishes
by symmetry between two non-degenerate states (s-triazine, PBE0, cc-pVDZ: the
coupling within 2e-4 of a finite difference) and is not zero where one of
the two states is a member of a degenerate pair of roots (there 0.3 to 1.2
percent, tests/test_coupling_degenerate_pairs_fd.py): such a coupling is
kept, warned about and flagged 'coupling_degenerate_state'
(`flag_degenerate_state`).

It cannot be routed through a moving-basis Fock-partial gradient, despite that
routine taking a full MO Fock partial: it differentiates in the MOVING
canonical basis, where the off-diagonal MO Fock is identically zero at every
geometry, so an off-diagonal gamma contributes nothing to it.

WHAT IS NOT HERE. The ground-to-excited coupling d_0n contracts the
occupied-virtual block of A, which is the coupled-perturbed rotation itself.
Everything ISC, rISC and internal conversion need BETWEEN excited states is
excited-excited.
"""
import numpy as np

from src.gradients.coupling_gap import gap_rule
from src.Base.numerics.numerics import (numerics_identity, require_same_identity,
                                        surface_numerics)
from src.Base.orbital_spaces import occupied_count
from src.gradients.orbital_coupling import (configuration_coupling,
                                            coupling_degenerate_pairs,
                                            ov_coupling)
from src.Base.numerical_flags import flag
from src.Base.numerics.constants import COUPLING_GAP_MIN, GROUND_SPIN_FACTOR


def state_to_state_density(nocc, xm, ym, xn, yn):
    """(gamma_oo, gamma_vv) between two singly excited states.

        gamma^vv_ab = sum_i (X^m_ia X^n_ib - Y^m_ia Y^n_ib)
        gamma^oo_ij = sum_a (X^m_ia X^n_ja - Y^m_ia Y^n_ja)

    Read off the transported RPA metric of `src.properties.nonadiabatic` at
    first order in the displacement, so the two routes share their convention
    for the minus sign and the spin factor rather than each choosing one. There
    is no occupied-virtual block: it would need a ground-state-like component
    the single-excitation ansatz does not carry.
    """
    x_m = np.asarray(xm, float).reshape(nocc, -1)
    y_m = np.asarray(ym, float).reshape(nocc, -1)
    x_n = np.asarray(xn, float).reshape(nocc, -1)
    y_n = np.asarray(yn, float).reshape(nocc, -1)
    return (x_m @ x_n.T - y_m @ y_n.T, x_m.T @ x_n - y_m.T @ y_n)


def ground_state_coupling(mol, mf, nocc, xn, yn, numerics):
    """(natm, 3) d_0n = <Psi_0 | d/dR Psi_n>, the S1 -> S0 coupling.

    ONE TERM, not two, and this is what makes it different from every
    excited-excited pair. <Psi_0|Phi_ia> = 0, so the amplitude derivative drops
    out identically and the whole coupling is the configurations moving:

        d_0n = sqrt(2) sum_ia (X^n - Y^n)_ia A_ia

    read off the transported RPA metric of `src.properties.nonadiabatic` at
    first order in the displacement.

    A_ia IS THE COUPLED-PERTURBED ROTATION, not a gauge choice. The
    excited-excited coupling touches only the block-diagonal blocks of A, whose
    within-block rotation a gauge fixes; the occupied-virtual block is
    physical, and

        A_ia = Sigma_ia + [ dF_ia - eps_a dS_ia ] / (eps_a - eps_i)

    So this needs a response solve where the other did not -- but it is still
    ONE Z-vector, because (X - Y) is a fixed vector and the energy denominator
    is absorbed into its weight. eps_a - eps_i never vanishes on a closed shell.
    numerics: the run's `Numerics` (that Z-vector's solve), required.
    """
    x = np.asarray(xn, float).reshape(nocc, -1)
    y = np.asarray(yn, float).reshape(nocc, -1)
    return ov_coupling(mol, mf, nocc, GROUND_SPIN_FACTOR * (x - y), numerics)


def flag_degenerate_state(omega, roots, keys, held):
    """Warn about and flag 'coupling_degenerate_state' where the coupling
    holds a degenerate orbital pair (`held`) and one of its two roots
    (positions `roots` into `omega`, state keys `keys`) has another root
    within COUPLING_GAP_MIN: the amplitude term then misses the
    self-energy's and the screening's dependence on the held pairs' Fock
    elements (module docstring). True where it flagged."""
    om = np.asarray(omega, float)
    if not np.asarray(held, bool).any():
        return False
    for key, r in zip(keys, roots):
        partner = np.abs(np.delete(om, r) - om[r])
        if partner.size and partner.min() < COUPLING_GAP_MIN:
            flag('coupling_degenerate_state',
                 f'state {key!r} has another root {partner.min():.2e} Ha away '
                 f'and the coupling {tuple(keys)!r} holds a degenerate '
                 f'orbital pair: its amplitude term misses the self-energy\'s '
                 f'and the screening\'s dependence on that pair\'s Fock '
                 f'element, a percent-level error on s-triazine; the '
                 f'coupling is kept', RuntimeWarning, stacklevel=3)
            return True
    return False


def require_evaluation_of(chain, evaluation, where):
    """Refuse an evaluation taken on other numerics than `chain`'s: its
    vectors are roots of another Casida matrix. A chain of None (the
    evaluation alone) or a hand-built one is not checked."""
    if chain is not None:
        require_same_identity(numerics_identity(chain),
                              getattr(evaluation, 'numerics_identity', None),
                              where)


def evaluated_root(evaluation, key):
    """(spin, root index, (omega, X, Y) of that spin) of state `key` of a
    `StateEvaluation`."""
    if key not in evaluation.root:
        raise ValueError(f'the evaluation holds no state {key!r}; it holds '
                         f'{tuple(evaluation.root)}')
    spin = evaluation.target[key][0]
    return spin, evaluation.root[key], evaluation.spectrum[spin]


def evaluated_coupling(evaluation, m, n, below_gap='refuse'):
    """(d_mn, diagnostics) in 1/Bohr between two roots of one
    `StateEvaluation`, m and n its state keys: the interstate numerator it
    computed over Omega_n - Omega_m, plus the configuration term's one
    Z-vector, solved on the evaluation's `Numerics` (`numerics`). The
    numerator is symmetric in the pair, so either ordering held in
    `evaluation.interstate` serves, and d_nm = -d_mn.

    below_gap: a pair closer than COUPLING_GAP_MIN is refused ('refuse'), or
    its coupling is NaN, warned about and flagged ('undefined',
    `coupling_gap.undefined_coupling`), with diagnostics 'gap' and 'undefined'.
    """
    pair = (m, n) if (m, n) in evaluation.interstate else (n, m)
    if pair not in evaluation.interstate:
        raise ValueError(f'the evaluation holds no interstate numerator for '
                         f'{(m, n)!r}; pass couplings=[{(m, n)!r}] to '
                         f'evaluate')
    flags = evaluation.require_scf_quality('evaluated_coupling')
    num, diags = evaluation.interstate[pair]
    spin_m, rm, (om, xm, ym) = evaluated_root(evaluation, m)
    spin_n, rn, (_, xn, yn) = evaluated_root(evaluation, n)
    if spin_m != spin_n:
        raise ValueError(f'{m!r} and {n!r} are of different spin')
    gap = float(om[rn] - om[rm])
    mol, mf = evaluation.mol, evaluation.mf
    nan = gap_rule(below_gap, gap, m, n, mol)
    if nan is not None:
        return nan, dict(diags, gap=gap, undefined=True, scf_flags=flags)
    nocc = occupied_count(mf)
    goo, gvv = state_to_state_density(nocc, xm[:, rm], ym[:, rm],
                                      xn[:, rn], yn[:, rn])
    held = coupling_degenerate_pairs(mf.mo_energy)
    csf = configuration_coupling(mol, mf, nocc, goo, gvv,
                                 getattr(evaluation, 'numerics', None),
                                 held=held)
    degenerate = flag_degenerate_state(om, (rm, rn), (m, n), held)
    amp = np.asarray(num) / gap
    return amp + csf, dict(diags, gap=gap, degenerate_state=degenerate,
                           branch_amplitude=float(np.abs(amp).max()),
                           branch_configuration=float(np.abs(csf).max()),
                           scf_flags=flags)


def analytic_coupling(chain, m, n, mol=None, mf=None, evaluation=None,
                      below_gap='refuse'):
    """(d_mn, diagnostics) in 1/Bohr between two BSE roots of `chain`.

    Antisymmetric in m <-> n: the interstate numerator is symmetric -- both
    orderings are averaged in the chain's interstate backward pass -- and the
    gap changes sign. One forward pass serves the numerator and the
    state-to-state density; the configuration term's Z-vector is solved on
    the chain's `Numerics`.

    evaluation: a `StateEvaluation` whose `interstate` holds the pair, m and n
    its state keys (`evaluated_coupling`); `chain` is not used except to
    refuse an evaluation of other numerics, and only the configuration term's
    Z-vector runs.

    below_gap: 'refuse' (a pair closer than COUPLING_GAP_MIN) or 'undefined'
    (its coupling NaN and flagged, `gap_rule`).
    """
    if m == n:
        raise ValueError('a derivative coupling needs two different roots')
    if evaluation is not None:
        require_evaluation_of(chain, evaluation, 'derivative coupling')
        return evaluated_coupling(evaluation, m, n, below_gap)
    chain.require_differentiable_environment()
    mol, mf = chain.mean_field(mol, mf)
    flags = chain.require_scf_quality(mf, 'analytic_coupling')
    shared, solution = chain.follower.forward(mol, mf)
    xn, yn = solution.x, solution.y
    # refused or undefined before the interstate pass is paid for
    gap = float(solution.omega[n] - solution.omega[m])
    nan = gap_rule(below_gap, gap, m, n, mol)
    if nan is not None:
        return nan, dict(gap=gap, undefined=True, scf_flags=flags)
    held = coupling_degenerate_pairs(mf.mo_energy)
    num, diags = chain.reverse.interstate_gradient_of(shared, solution, m, n,
                                                      held=held)
    rm, rn = m, n
    nocc = occupied_count(mf)
    goo, gvv = state_to_state_density(nocc, xn[:, rm], yn[:, rm],
                                      xn[:, rn], yn[:, rn])
    csf = configuration_coupling(mol, mf, nocc, goo, gvv,
                                 surface_numerics(chain), held=held)
    degenerate = flag_degenerate_state(solution.omega, (rm, rn), (m, n), held)
    amp = num / diags['gap']
    return amp + csf, dict(diags, degenerate_state=degenerate,
                           branch_amplitude=float(np.abs(amp).max()),
                           branch_configuration=float(np.abs(csf).max()),
                           scf_flags=flags)


def analytic_ground_coupling(chain, n, mol=None, mf=None, evaluation=None):
    """(d_0n, diagnostics) in 1/Bohr between the ground state and BSE root `n`.

    The S1 -> S0 internal-conversion coupling. One Z-vector and no displaced
    solve; see `ground_state_coupling` for why it has no amplitude term.

    evaluation: a `StateEvaluation` holding state `n` (a key of it, a
    singlet); its vectors and mean field are used and no forward pass runs.
    """
    if evaluation is not None:
        require_evaluation_of(chain, evaluation, 'ground-state coupling')
        spin, root, (om, xn, yn) = evaluated_root(evaluation, n)
        if spin != 'singlet':
            raise ValueError(f'd_0n couples the closed-shell ground state to a '
                             f'singlet; state {n!r} is a {spin}')
        flags = evaluation.require_scf_quality('analytic_ground_coupling')
        mol, mf = evaluation.mol, evaluation.mf
        numerics = getattr(evaluation, 'numerics', None)
    else:
        if chain.spin != 'singlet':
            raise ValueError(f'd_0n couples the closed-shell ground state to a '
                             f'singlet; this chain solves {chain.spin} roots')
        chain.require_differentiable_environment()
        mol, mf = chain.mean_field(mol, mf)
        flags = chain.require_scf_quality(mf, 'analytic_ground_coupling')
        solution = chain.follower.forward(mol, mf)[1]
        om, xn, yn = solution.omega, solution.x, solution.y
        root = n
        numerics = surface_numerics(chain)
    d = ground_state_coupling(mol, mf, occupied_count(mf), xn[:, root],
                              yn[:, root], numerics)
    return d, {'omega_n': float(om[root]), 'gap': float(om[root]),
               'branch_configuration': float(np.abs(d).max()),
               'scf_flags': flags}
