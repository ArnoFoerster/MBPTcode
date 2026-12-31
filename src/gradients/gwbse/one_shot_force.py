"""The nuclear gradient of the one-shot state-specific free energy of a GW-BSE
state (`one_shot_solvation`),

    G = G_0 + Omega + T,     T = 1/2 (rho|dW|rho),   dW = W[v + v_reac] - W[v],

v_reac at eps_static and rho the unrelaxed density of the state's amplitudes.

What moves. The surface charges q0 are the ground state's own, so G_0 is
stationary in them and in the orbitals; Omega + T is stationary in neither, and
T is not stationary in the amplitudes. Everything goes through one reverse pass
of the excited-state chain.

1. The charges follow the ground state's density, so Omega + T is differentiated
   on the mean field as the self-consistent field of the continuum
   (`state_model.GWBSEState.equilibrated_mean_field`): its response kernel holds
   the continuum's equilibrium response at eps_static, and its Fock derivative
   the motion of the cavity and of the charges on it. One orbital response
   serves the excitation energy, the term and the charges.

2. The amplitudes u = (X, Y) answer dT/du, which is twice the root's own
   potential dW rho between its orbitals,

       dT/dX = 2 (X v_vv - v_oo X),   v = dW rho,   and the same for Y.

   Their response is a bra z beside the root (`element_derivative`): the
   gradient is (u + z)^T (dL/dR) u, one element of one fold.

3. T in the bare auxiliary gauge. With the bare static screening W, the fitted
   density a = D^T rho_grid, the metric V and N = V^(-1/2) c V^(-1/2), c the
   continuum's kernel on the auxiliary basis,

       T = 1/2 a^T (S - W) a,   S = (W^-1 - K)^-1,   K = N (1 + N)^-1.

   With y = W a, s = S a = (1 - W K)^-1 y and w = s - K s,

       dT/da = s - y
       dT/dW = 1/2 [(a + K s)(a + K s)^T - a a^T]
       dT/dN = 1/2 w w^T.

   The first two join the adjoints the kernel's own direct term has in the same
   gauge, so no second screening sweep and no second grid factor is needed. The
   third is a density p = V^(-1/2) w on the auxiliary basis: 1/2 p p^T on c, the
   continuum's own derivative, and -1/2 (p r^T + r p^T) on V^(1/2), r = V^(-1/2)
   c p.

On a dRPA ground state the energy holds F(q1), q1 = q0 + Q V[p] the charges the
excitation moves them to (`one_shot_solvation`, The cross term): F(q0) and C
together. Its derivative is F's own on the reference converged in q1, those
charges held: a reverse pass and an orbital response
(`RPAGroundStateChain.correction_response`), with the interaction of F's density
d = dF/dh and q1 as the basis and the sites move; and lam . dq1/dR, lam the
potential of d on the cavity. With zeta = Q lam,

    lam . dq1 = lam^T dQ (V[D_0] + V[p]) + zeta . dV[D_0] + zeta . dV[p],

D_0 the reference's density and V[D_0] the nuclei's potential with it. The
derivatives at fixed densities are the cavity's and the integrals'. The two
densities' own ride the reverse pass above. Tr[h(zeta) dD_0], h(zeta) the
operator of the charges zeta, is one more orbital-rotation gradient before the
orbital response. zeta . V[dp] is l . dp, l the potential of -zeta on the
auxiliary functions: with b = V^(-1/2) l, t = (1 - K) b and g = S t the
derivatives of l . p are

    d/da = g
    d/dW = sym[(t + K g)(a + K s)^T]
    d/dN = sym[w_b w^T],    w_b = (1 - K)(g - b)
    d/dV^(1/2) = -sym[p b^T] at fixed N,

which join those of T (`dressing_adjoint`), g the amplitudes' response too. The
ground state's own surface has no excitation and no dq: F(q0) on the mean field
in the continuum (`GWBSEState.ground_correction_force`). 1/2 lam^T Q lam, the
part of the medium's answer no term holds, is reported with every force
('ground_polarization').

Two states close by. z holds sum_m u_m (-2 V_mn) / (Omega_m - Omega_n) over the
other states m of the spin, V_mn = (rho_nn|dW|rho_nm) the medium's coupling of
the two through the state's own density (with F's, on a dRPA ground state).
|V_mn / (Omega_m - Omega_n)| is the weight, to first order, with which m enters
the state that is self-consistent with its reaction field. The one-shot energy
leaves that mixing out, so where it is large the energy follows the unmixed
state and its force grows as 1 / gap;
two degenerate states have no such energy at all, since T depends on which pair
of vectors was taken. The largest weight is returned with every force. Above
ONE_SHOT_MIXING_MAX it is flagged 'one_shot_state_mixing', and where the gap is
below COUPLING_GAP_MIN too the force is refused as a failed step. The roots the
solver did not hold are judged together: half the norm of their part of z, which
a single close one dominates, and the mean of their gaps over it.

Covered: what `one_shot_solvation` covers, on separable factors, and on
density-fitted ones for a state without linear response.
"""
from dataclasses import dataclass, replace

import numpy as np

from src.Base.factorization.distributed_isdf_jk import release_interaction_kernels
from src.Base.factorization.factor_storage import is_sliced
from src.Base.factorization.sliced_factors import GridTileRows
from src.Base.numerical_flags import flag
from src.Base.numerics.constants import COUPLING_GAP_MIN, ONE_SHOT_MIXING_MAX
from src.Base.step_failed import StepFailed
from src.Base.utils.parallel.mpi_grid import current_comm, lockstep
from src.environments import solvation_loop as sl
from src.gradients.gwbse.element_derivative import element_response
from src.gradients.gwbse.one_shot_solvation import (amplitude_blocks,
                                                    auxiliary_density,
                                                    StaticDressing,
                                                    bare_kernel_factors,
                                                    refuse_not_covered)
from src.gradients.gwbse.qp_factors import is_density_fitted
from src.gradients.gwbse.reverse_fold import BareScreeningTerm
from src.gradients.isdf_adjoint_pieces import sqrtm_adjoint, two_centre_adjoint
from src.gradients.isdf_derivatives import orbital_rotation_rows


#: What a force without an amplitude response reports (`responding_bra`).
NO_RESPONSE = {'mixing': 0.0, 'neighbour': None, 'unsolved': 0.0,
               'iterations': None}


@dataclass(eq=False)
class DressingAdjoint:
    """T of one auxiliary density, or T + l . p, and its adjoints (module
    docstring): `energy`, T in Hartree, `density`, p (naux,), `a_bar` on the
    density, `w_bar` on the bare static screening, and `gradient` (natm, 3),
    the nuclear derivative through the metric and the continuum's kernel."""

    energy: float
    density: np.ndarray
    a_bar: np.ndarray
    w_bar: np.ndarray
    gradient: np.ndarray


def symmetric_outer(u, v):
    """(u v^T + v u^T) / 2."""
    return 0.5 * (np.outer(u, v) + np.outer(v, u))


def dressing_adjoint(auxmol, interaction, w_bare, a, source=None):
    """The `DressingAdjoint` of the auxiliary density `a` (naux,) in the bare
    gauge; interaction: the continuum at one dielectric constant
    (`ReactionField.interaction`). source: l (naux,), held, where the adjoints
    are those of T + l . p; None: of T."""
    dressing = StaticDressing(auxmol, interaction, w_bare)
    inverse_root, kernel, k = (dressing.inverse_root, dressing.kernel,
                               dressing.k)
    y = w_bare @ a
    s = dressing.screened(a)
    left = a + k @ s
    p = dressing.density(s)
    r = inverse_root @ (kernel @ p)
    a_bar = s - y
    w_bar = 0.5 * (np.outer(left, left) - np.outer(a, a))
    root_bar = -symmetric_outer(p, r)
    kernel_bar = 0.5 * np.outer(p, p)
    if source is not None:
        b = inverse_root @ source
        t = b - k @ b
        g = dressing.screened(t)
        p_b = dressing.density(g - b)
        r_b = inverse_root @ (kernel @ p_b)
        a_bar = a_bar + g
        w_bar += symmetric_outer(t + k @ g, left)
        root_bar -= (symmetric_outer(p_b, r) + symmetric_outer(r_b, p)
                     + symmetric_outer(p, b))
        kernel_bar += symmetric_outer(p, p_b)
    return DressingAdjoint(
        energy=0.5 * float(a @ (s - y)), density=p, a_bar=a_bar, w_bar=w_bar,
        gradient=(two_centre_adjoint(auxmol, sqrtm_adjoint(dressing.metric,
                                                           root_bar))
                  + interaction.aux_kernel_adjoint(auxmol, kernel_bar)))


@dataclass(eq=False)
class MovedCorrection:
    """F in the charges the excitation moves them to, for the force (module
    docstring): `gradient` (natm, 3), F's own derivative with those charges
    held, their sites and the basis moving; `potential` lam and `charges`
    zeta = Q lam (nsites,) of F's density; `polarization` 1/2 lam . zeta in
    Hartree."""

    gradient: np.ndarray
    potential: np.ndarray
    charges: np.ndarray
    polarization: float


def moved_correction(state, field):
    """The `MovedCorrection` of `state` after `one_shot_solvation.one_shot` in
    `field`, whose moved charges and mean field in them it holds (`moved`)."""
    q, mf = state.moved
    gradient, density = state.ground_chain.correction_response(state.mol, mf)
    density = lockstep(0.5 * (density + density.T))
    potential = field.electronic_potential(density)
    charges = np.asarray(field.charges(potential), float)
    return MovedCorrection(
        np.asarray(gradient, float)
        + field.charge_force(density, q, nuclei=False),
        potential, charges, 0.5 * float(potential @ charges))


def charges_of_densities_force(field, auxmol, moved, dm_0, density):
    """(natm, 3) of lam . d(Q (V[D_0] + V[p])) at fixed densities (module
    docstring): dm_0 the reference's AO density, `density` p on the auxiliary
    functions; moved: the `MovedCorrection`."""
    interaction = field.interaction('static')
    v = field.potential(dm_0) + interaction.aux_density_potential(auxmol,
                                                                 density)
    return (field.response_force(moved.potential, v)
            + field.charge_force(dm_0, moved.charges)
            + interaction.aux_charge_force(auxmol, density, moved.charges))


def density_rotation_gradient(mf, h, nocc):
    """(norb, norb) the orbital-rotation gradient of Tr[h D], D the closed
    shell density of `mf` and h an AO operator held fixed."""
    C = np.asarray(mf.mo_coeff, float)
    y = np.zeros((C.shape[1],) * 2)
    y[:, :nocc] = 4.0 * (C.T @ h @ C[:, :nocc])
    return y


def density_adjoints(chain, x_mo, d, density, a_bar):
    """(x_bar, d_bar, v) of an adjoint a_bar on the auxiliary index of the
    density sum_pq density_pq phi_p phi_q: the adjoints on X_mo and D (on the
    density-fitted factor B and None), laid out as the chain's reverse pass
    holds its own, and the matrix v_pq = (pq|a_bar) that density reads."""
    if is_density_fitted(x_mo):
        return (np.multiply.outer(a_bar, density), None,
                np.tensordot(a_bar, x_mo.B, axes=1))
    sliced = is_sliced(x_mo)
    x = x_mo.X_mo if sliced else x_mo
    folded = x @ density
    rho = np.einsum('gp,gp->g', folded, x)
    potential = (d.D if sliced else d) @ a_bar
    parts = (2.0 * potential[:, None] * folded, np.multiply.outer(rho, a_bar),
             potential[:, None] * x)
    if sliced:
        block = chain.reverse.adjoint_rows(x_mo)
        comm = x_mo.require(current_comm()).comm
        parts = tuple(GridTileRows.from_blocks(a, x_mo.npts, block, comm)
                      for a in parts)
    x_bar, d_bar, potential_x = parts
    return x_bar, d_bar, orbital_rotation_rows(x_mo, potential_x,
                                               chain.fit_block)


def amplitude_derivative(v, x, y, nocc):
    """(dT/dX, dT/dY), each (n_ov,), of T = 1/2 (rho|dW|rho) for the root
    (X, Y): v = dW rho between the orbitals (module docstring, 2)."""
    v_oo, v_vv = v[:nocc, :nocc], v[nocc:, nocc:]
    return tuple(2.0 * (c @ v_vv - v_oo @ c).ravel()
                 for c in (np.reshape(u, (nocc, -1)) for u in (x, y)))


def state_mixing(solution, root, rhs):
    """(weight, gap, neighbour) of the solved root that the medium mixes most
    into `root` (module docstring, Two states close by): |V_mn / (Omega_m -
    Omega_n)|, |Omega_m - Omega_n| and m, (0.0, inf, None) where no other root
    was solved. rhs: (dT/dX, dT/dY)."""
    coupling = 0.5 * np.abs(solution.x.T @ rhs[0] + solution.y.T @ rhs[1])
    gap = np.abs(np.asarray(solution.omega, float) - solution.omega[root])
    coupling[root], gap[root] = 0.0, 1.0
    with np.errstate(divide='ignore', invalid='ignore'):
        weight = np.where(coupling > 0.0, coupling / gap, 0.0)
    m = int(np.argmax(weight))
    if weight[m] == 0.0:
        return 0.0, np.inf, None
    return float(weight[m]), float(gap[m]), m


def unsolved_mixing(z, rhs):
    """(weight, gap) of the roots the solver did not hold, from their part z of
    the response to `rhs`, each (dX, dY) stacked or dX alone (Tamm-Dancoff):
    1/2 |z| in the norm X^2 - Y^2, and -z.rhs / |z|^2, the mean of their gaps
    (module docstring); (0.0, inf) where z is zero."""
    x, y = z if len(z) == 2 else (z[0], np.zeros(1))
    norm = abs(float(x @ x - y @ y))
    if norm == 0.0:
        return 0.0, np.inf
    pull = -sum(float(a @ b) for a, b in zip(z, rhs))
    return 0.5 * float(np.sqrt(norm)), abs(pull) / norm


def judge_mixing(weight, gap, root, other, flags=None):
    """Flag a mixing of `other` (words) into `root` above ONE_SHOT_MIXING_MAX
    into `flags`, and refuse it at a closed gap (module docstring)."""
    if weight <= ONE_SHOT_MIXING_MAX:
        return
    text = (f'the medium mixes {other} into root {root}, {gap:.2e} Ha away, '
            f'with weight {weight:.2f}, above ONE_SHOT_MIXING_MAX = '
            f'{ONE_SHOT_MIXING_MAX}: the one-shot energy leaves that mixing out')
    if gap < COUPLING_GAP_MIN:
        raise StepFailed(f'{text}, and at this gap its force is not defined')
    flag('one_shot_state_mixing', text, RuntimeWarning, stacklevel=3,
         into=flags)


def responding_bra(chain, shared, solution, root, rhs, flags=None):
    """((X, Y) of the root with its amplitudes' response to rhs = (dT/dX,
    dT/dY) added, info), or (None, info) where rhs is zero; info: 'mixing',
    the largest weight, 'neighbour', the solved root it belongs to (None: no
    root, or the unsolved ones), 'unsolved', the weight of those
    (`unsolved_mixing`), and the response's 'iterations'. Both weights are
    judged (`judge_mixing`)."""
    if not (np.any(rhs[0]) or np.any(rhs[1])):
        return None, dict(NO_RESPONSE)
    weight, gap, neighbour = state_mixing(solution, root, rhs)
    judge_mixing(weight, gap, root, f'root {neighbour}', flags)
    x, y = solution.x[:, root], solution.y[:, root]
    tda = chain.bse_tda
    follower = chain.follower
    held, rest, info = element_response(
        solution, root, rhs[0] if tda else np.concatenate(rhs),
        action=lambda: (follower.pair_action if tda
                        else follower.full_pair_action)(shared),
        key=(chain.spin, root), mol=shared.mol, below_gap=None)
    held, rest = lockstep((held[:, 0], rest[:, 0]))
    n = len(x)
    unsolved, gap = unsolved_mixing(
        (rest,) if tda else (rest[:n], rest[n:]), rhs)
    judge_mixing(unsolved, gap, root, 'the roots beyond the solved ones', flags)
    z = held + rest
    bra = (x + z, y) if tda else (x + z[:n], y + z[n:])
    return bra, {'mixing': max(weight, unsolved),
                 'neighbour': neighbour if weight >= unsolved else None,
                 'unsolved': unsolved, 'iterations': info['iterations']}


def excitation_force(state, field, flags=None, moved=None):
    """((natm, 3), info) of d(Omega + T)/dR for `state` evaluated in the
    ground state's equilibrium charges in `field`, with lam . dq1/dR of a dRPA
    ground state's `moved` (`MovedCorrection`; the part at fixed q1 is in its
    gradient); info: `responding_bra`'s and 'term', T in Hartree. In a medium
    without sites it is the excitation's own gradient."""
    chain, mol, mf = state.chain, state.mol, state.mf
    if not field.nsites:
        return (np.asarray(chain.excitation_gradient(mol, mf)[0], float),
                dict(NO_RESPONSE, term=0.0))
    chain.require_differentiable_environment()
    chain.require_scf_quality(mf, 'excitation_force')
    root, shared, solution = chain.follower.tracked(mol, mf)
    release_interaction_kernels(mf)
    nocc = chain.nocc
    x, y = solution.x[:, root], solution.y[:, root]
    electron, hole = amplitude_blocks(x, y, nocc)
    x_mo, d, w_bare = bare_kernel_factors(chain, shared)
    density = np.zeros((len(shared.eps),) * 2)
    density[nocc:, nocc:], density[:nocc, :nocc] = electron, -hole
    interaction = field.interaction('static')
    source = (None if moved is None else
              interaction.aux_charge_potential(shared.auxmol, moved.charges))
    dressing = dressing_adjoint(
        shared.auxmol, interaction, w_bare,
        auxiliary_density(x_mo, d, density, slice(None)), source)
    x_bar, d_bar, v = density_adjoints(chain, x_mo, d, density,
                                       lockstep(dressing.a_bar))
    bra, info = responding_bra(
        chain, shared, solution, root,
        lockstep(amplitude_derivative(v, x, y, nocc)), flags)
    responding = replace(shared,
                         mf=state.equilibrated_mean_field(shared.mf, field))
    own, y_extra = dressing.gradient, None
    if moved is not None:
        own = own + charges_of_densities_force(
            field, shared.auxmol, moved, np.asarray(shared.mf.make_rdm1()),
            dressing.density)
        y_extra = lockstep(density_rotation_gradient(
            shared.mf, field.operator(moved.charges)[0], nocc))
    gradient, _ = chain.reverse.gradient_with(
        responding, solution, root,
        BareScreeningTerm(dressing.w_bar, x_bar, d_bar, bra, y_extra))
    return (np.asarray(gradient, float) + own,
            dict(info, term=dressing.energy))


def force(ground, state, field, ground_loop, flags=None):
    """((natm, 3), info) of dG/dR (module docstring): the reference's
    equilibrium force (`solvation_loop.force` on its loop `ground_loop`), on a
    dRPA ground state that of F, and for an excited state `excitation_force`,
    whose info it returns, on a dRPA ground state in a medium with
    'ground_polarization' in Hartree. `state` was evaluated in the charges of
    `ground_loop` (`one_shot_solvation.one_shot` or `one_shot_ground`); flags:
    a list the flags' entries are appended to."""
    refuse_not_covered(ground, state, False)
    sl.require_field_lr(state, field)
    F = np.asarray(sl.force(ground, field, ground_loop, flags), float)
    # F's before the excitation's, which lets the mean field's kernels go
    moved = None
    if state.ground == 'rpa' and state.spin is not None and field.nsites:
        moved = moved_correction(state, field)
        F = F + moved.gradient
    elif state.ground == 'rpa':
        F = F + state.ground_correction_force(field)
    if state.spin is None:
        return lockstep(F), dict(NO_RESPONSE, term=0.0)
    of_state, info = excitation_force(state, field, flags, moved)
    if moved is not None:
        info['ground_polarization'] = moved.polarization
    return lockstep(F + of_state), info
