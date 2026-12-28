"""One-shot state-specific solvation of a GW-BSE state: the energies (the
force is `one_shot_force`).

The ground state (Hartree-Fock or Kohn-Sham) stands in its own equilibrium
charges q0 at eps_static, with the free energy G_0. One GW-BSE in the field of
q0 gives Omega, and the reaction field of the excitation's density difference
rho is added once, in the solute's screened response:

    equilibrium            G   = G_0 + Omega + 1/2 (rho|dW(eps_static)|rho)
    vertical absorption    w   =       Omega + 1/2 (rho|dW(eps_inf)|rho)
    vertical emission      w   =       Omega + (rho|dW(eps_static)|rho)
                                             - 1/2 (rho|dW(eps_inf)|rho)
    dW(eps) = W[v + v_reac(eps)] - W[v]

both W static, on the chi0 of the orbitals in q0. On a dRPA ground state
(`ground='rpa'` on the state's model) q0 stays the equilibrium of the
reference's density, and

    G_0 = G_ref(q0) + F,    F = E_c^dRPA + E_x^exact - E_xc

with F on the orbitals in q0 (`RPAGroundStateChain.correction`).
`one_shot_ground` is G_0 as the ground state's own surface.

The cross term. The density of F and the excitation's meet in the medium: the
excitation moves the surface charges by dq, and F answers them. Each energy
above holds, once,

    C = F(q0 + dq) - F(q0),    dq = Q V[p],
    p = V^(-1/2) (1 - K) S a

with Q at eps_static, a the density difference on the auxiliary basis, p the
density the medium answers, the solute's screened response to both included
(`StaticDressing.density`: the derivative of T in v_reac is 1/2 p p^T), V[p] its
potential on the cavity and F(q0 + dq) on the reference converged in the moved
charges. To first order in the medium C is v_c Q v_X, v_c the potential
of F's own density. In the equilibrium of either state the slow charges hold
the other density's part, so the absorption and the emission take C whole, at
eps_static. What the scheme leaves out is 1/2 v_c Q v_c, the medium's answer to
F's density alone. At one geometry it is the same for every state to that order;
the force reports it with F's density in the moved charges, which differ from
state to state (`one_shot_force`, 'ground_polarization').

Omega is that of the state-specific loop's first cycle (`state_model.GWBSEState`): quasiparticle
energies and direct term on the bare interaction, a singlet's exchange on v +
v_reac(eps_inf).

The density. rho is the unrelaxed amplitude density, an electron part and a
hole part,

    rho_ab = sum_i (X_ia X_ib + Y_ia Y_ib)
    rho_ij = -sum_a (X_ia X_ja + Y_ia Y_ja),

one electron and one hole in the Tamm-Dancoff form and 1 + 2 |Y|^2 of each
for the full BSE, whose vectors are normalized to |X|^2 - |Y|^2 = 1: the
derivative of Omega in the diagonal blocks of a one-electron operator, not a
renormalized one. A triplet takes the same formula and no linear response.

Why the screened interaction. With chi the interacting response,

    dW = (1 + W chi0) [v_reac^-1 - chi]^-1 (1 + chi0 W):

the outer factors relax the orbitals around rho and the middle one lets the
solute and the medium polarize each other. To second order in the density
difference this is the converged loop's energy, except that the relaxation is
the static RPA one of the fixed amplitudes. The loop's own density is dOmega/dh:
it responds with the mean field's kernel and through the quasiparticle
equation and W. The two differ already at first order in the reaction field.

Emission. The slow part of the medium has a free energy quadratic in its
polarization. Relaxing it around the state gains L = 1/2 (rho|dW(eps_inf) -
dW(eps_static)|rho), and the ground state left in that polarization lies the
same L above its own equilibrium, so the two vertical energies are 2 L apart.

What must not be combined with the term: an orbital-relaxed density (the
relaxation twice); Eq. (18) on the levels or a dressed direct term (the fast
response twice), so a chain in such a continuum is refused.

Diagnostics. Beside the term of each response, the energy of the other three
combinations of density and operator:

    c1   orbital-relaxed   bare Q     the loop's first-order term
    c2   unrelaxed         bare Q
    c3   orbital-relaxed   dW         the relaxation counted twice

with Q the medium's response on the cavity (`ReactionField.charges`). c1 and
c3 need the relaxed density, one excitation gradient more
(`relaxed_density=True`).

The error of the fit. The term reads rho through its Coulomb fit in the
auxiliary basis, as W does; c1 and c2 take the exact potential of the density
on the cavity. 'c2_fit' is c2 of the fitted density, the term with chi0 = 0, on
the same cavity and the same symmetrized response, so c2_fit - c2 is what the
auxiliary basis costs at that density, and the size of the error to expect in
the term. An auxiliary set made for correlation energies represents pair
densities, not the far potential of an occupied or virtual density: water in
cc-pVDZ-RI loses some percent.

Not covered, and refused: an open shell. Solvent shifts of the single
quasiparticle levels are not part of the result.

Factors. The densities and dW are contracted in the auxiliary basis of the
chain's own factors, separable or density fitted: the bare W of the BSE kernel
is carried into each dressed gauge by congruence, so chi0 is built once.
"""
import numpy as np

from src.Base.factorization.factor_storage import is_sliced
from src.Base.factorization.separable_ri import aux_metric_sqrt
from src.Base.utils.parallel.mpi_grid import lockstep
from src.SingleReference.GW.reaction_field import bare_screening, sliced_density
from src.environments.environment import dresses_interaction, environment_label
from src.environments.solvation_loop import equilibrate, require_field_lr
from src.environments.solvent_vocabulary import ONE_SHOT
from src.environments.split_equilibrium import ClassicalStateSpecific
from src.gradients.gwbse.qp_factors import is_density_fitted
from src.gradients.rpa.df_factorization import inverse_metric_root

#: The two energies of the scheme and the response of the medium each reads.
RESPONSE_OF = {'equilibrium': 'static', 'vertical': 'fast'}


def amplitude_blocks(x, y, nocc):
    """(electron, hole): the virtual and the occupied block of the unrelaxed
    density of one root (X, Y) of n_ov amplitudes, both positive
    semidefinite; the density difference is electron minus hole."""
    x, y = (np.asarray(v, float).reshape(nocc, -1) for v in (x, y))
    return x.T @ x + y.T @ y, x @ x.T + y @ y.T


def bare_kernel_factors(chain, shared):
    """(X_mo, D, W) of `shared` in the bare auxiliary gauge, W the static
    screening of the BSE's direct term; refused on a chain whose levels and
    direct term carry the continuum already (module docstring)."""
    env = chain.environment_at(shared.mol)
    dressed = dresses_interaction(env, shared.auxmol)
    if dressed and not isinstance(env, ClassicalStateSpecific):
        raise ValueError(
            f'this chain stands in {environment_label(env)}, whose reaction '
            'field already dresses the quasiparticle levels and the direct '
            'term: the one-shot state-specific term would count the fast '
            'response twice. Give the state the linear-response term alone '
            '(GWBSEState with the field\'s transition_environment())')
    if shared.split is not None:
        return shared.x_mo, shared.split.d, shared.split.w
    if dressed and not is_density_fitted(shared.x_mo):
        raise NotImplementedError(
            f'residues={chain.residue_route!r} keeps no factor in the bare '
            'gauge beside the one of the linear-response term: take another '
            'quasiparticle route, or the state without its linear response')
    return shared.x_mo, shared.d, shared.w_aux


def auxiliary_density(x_mo, d, block, orbitals):
    """(naux,) the density sum_pq block_pq phi_p phi_q of a slice of the
    orbitals, projected on the auxiliary index of D (or of the density-fitted
    factor): the projection `reaction_field.orbital_densities` makes of the
    orbital densities. Rows of sliced factors are summed over the grid."""
    if is_density_fitted(x_mo):
        return np.tensordot(x_mo.B[:, orbitals, orbitals], block, axes=2)
    rows = (x_mo.X_mo if is_sliced(x_mo) else x_mo)[:, orbitals]
    rho = np.einsum('gp,gp->g', rows @ block, rows)[:, None]
    if is_sliced(x_mo):
        return sliced_density(x_mo, d, rho, 'density difference')[:, 0]
    return (d.T @ rho)[:, 0]


def dressed_gauge(auxmol, interaction):
    """T with V^(1/2) T T^T V^(1/2) = V + vtilde: the map from the bare
    auxiliary gauge to the one dressed by `interaction` (None: bare)."""
    V = auxmol.intor('int2c2e', aosym='s1')
    return inverse_metric_root(V) @ aux_metric_sqrt(auxmol, interaction, V=V)


def screened_reaction_field(a, w_bare, t):
    """A^T dW A for auxiliary densities A (naux, k) in the bare gauge: the
    static W on v + vtilde less the one on v, on the one chi0 `w_bare` was
    built from; t: `dressed_gauge`."""
    dressed = t.T @ a
    return (dressed.T @ bare_screening(w_bare, t) @ dressed
            - a.T @ w_bare @ a)


def fitted_energy(a, t):
    """The reaction-field energy of an auxiliary density in the bare gauge
    without the solute's response, 1/2 (rho|vtilde|rho) of the fit."""
    dressed = t.T @ a
    return 0.5 * float(dressed @ dressed - a @ a)


def state_specific_parts(electron, hole, w_bare, t):
    """The term 1/2 (rho|dW|rho) of rho = electron - hole, two auxiliary
    densities in the bare gauge, and its parts, in Hartree: 'hole_hole' and
    'particle_particle', the polarization energies of the two charges (each
    <= 0), and 'hole_particle', their interaction through the medium."""
    m = screened_reaction_field(np.column_stack([hole, electron]), w_bare, t)
    parts = {'hole_hole': 0.5 * float(m[0, 0]),
             'particle_particle': 0.5 * float(m[1, 1]),
             'hole_particle': -0.5 * float(m[0, 1] + m[1, 0])}
    return dict(term=sum(parts.values()), **parts)


class StaticDressing:
    """The solute's static screening W inside a continuum, on the auxiliary
    basis in the bare gauge: with the metric V, the continuum's kernel c and
    N = V^(-1/2) c V^(-1/2), the screened interaction of the two together is
    S = (W^-1 - K)^-1, K = N (1 + N)^-1.

    interaction: the continuum at one dielectric constant
    (`ReactionField.interaction`); w_bare: W (naux, naux)."""

    def __init__(self, auxmol, interaction, w_bare):
        self.metric = auxmol.intor('int2c2e', aosym='s1')
        self.inverse_root = inverse_metric_root(self.metric)
        self.kernel = interaction.aux_kernel(auxmol)
        n = self.inverse_root @ self.kernel @ self.inverse_root
        k = np.linalg.solve(np.eye(len(n)) + n, n)
        self.k = 0.5 * (k + k.T)
        self.w_bare = w_bare

    def screened(self, a):
        """S a of an auxiliary density a."""
        return np.linalg.solve(np.eye(len(self.k)) - self.w_bare @ self.k,
                               self.w_bare @ a)

    def density(self, s):
        """V^(-1/2) (1 - K) s, for s = S a the coefficients, on the auxiliary
        functions, of the density the medium answers: a in the solute's
        response, that response in the medium's field."""
        return self.inverse_root @ (s - self.k @ s)


def moved_charges(field, auxmol, w_bare, a):
    """(nsites,) dq, what the auxiliary density `a` moves the surface charges
    by at eps_static in the solute's screened response (module docstring, The
    cross term); rank 0's."""
    interaction = field.interaction('static')
    dressing = StaticDressing(auxmol, interaction, w_bare)
    density = dressing.density(dressing.screened(a))
    return lockstep(np.asarray(field.charges(
        interaction.aux_density_potential(auxmol, density)), float))


def cavity_energy(field, dv, response):
    """1/2 dV^T Q dV in Hartree of a potential on the medium's sites."""
    return 0.5 * float(dv @ field.charges(dv, response))


def refuse_not_covered(ground, state, relaxed_density):
    """Refuse what the scheme does not cover (module docstring)."""
    if ground.spin is not None or ground.ground != 'dft':
        raise ValueError(
            f'{ONE_SHOT}: the charges are those of the reference\'s own '
            "density: hand its model (spin None, ground 'dft') as ground, and "
            'the dRPA ground state as the state\'s')
    if state.spin is None and state.ground == 'dft':
        raise ValueError(f'{ONE_SHOT}: the reference\'s own energy is its '
                         'loop\'s; hand an excited state, or the dRPA ground '
                         'state, as state')
    if state.mol.spin != 0:
        raise ValueError(f'{ONE_SHOT} on an open shell (spin '
                         f'{state.mol.spin}): the states are those of a '
                         'closed-shell reference')
    if relaxed_density and state.loop_density != 'relaxed':
        raise ValueError(
            f'relaxed_density=True with solvent.loop_density='
            f'{state.loop_density!r}: the state model then hands out the '
            "unrelaxed density; c1 and c3 need 'relaxed'")


def reference_free_energy(state, ground_loop):
    """(G_0, record) of the state's ground in the charges of the reference's
    loop, whose mean field `state` holds: the loop's free energy, on a dRPA
    ground state with F added (module docstring); record: its parts there,
    {'G_ref', 'correction', 'e_c'}, else empty."""
    if state.ground == 'dft':
        return ground_loop.energy, {}
    parts = state.ground_correction()
    return (ground_loop.energy + parts['correction'],
            {'ground': dict(parts, G_ref=float(ground_loop.energy))})


def one_shot_ground(ground, state, field, ground_loop=None, flags=None,
                    **loop_kw):
    """G_0 of a dRPA ground state in the charges of the reference (module
    docstring), in Hartree: the surface the excited states' G stands on.
    ground: the reference's model; state: the model with spin None and ground
    'rpa'; the rest and the record as `one_shot`'s, whose 'G_0', 'ground',
    'converged', 'flags' and 'equilibrium' ('G' alone) it holds."""
    refuse_not_covered(ground, state, False)
    if ground_loop is None:
        ground_loop = equilibrate(ground, field, **loop_kw)
    raised = state.reference_in(*field.operator(ground_loop.q))
    if flags is not None:
        flags.extend(raised)
    g_0, parts = reference_free_energy(state, ground_loop)
    return lockstep(dict(
        scheme=ONE_SHOT, spin=None, G_0=float(g_0), **parts,
        equilibrium={'G': float(g_0)}, converged=bool(ground_loop.converged),
        flags=sorted({f['flag'] for f in list(ground_loop.flags) + raised})))


def one_shot(ground, state, field, ground_loop=None, relaxed_density=False,
             flags=None, **loop_kw):
    """The one-shot state-specific energies of `state` at its geometry
    (module docstring), in Hartree.

    ground, state: `GWBSEState` models of one molecule, the reference (on its
    own energy, `ground='dft'`) and an excited root, on either ground state,
    whose `lr_environment` is the field's
    `transition_environment()` for a singlet (None leaves its linear response
    out); field: the medium (`reaction_field.ReactionField`). ground_loop: the
    reference's equilibrium loop in `field` where the caller has it
    (`solvation_loop.equilibrate`), so two states share one; None runs it.
    relaxed_density: also c1, c3 and the size of the relaxation, for one
    excitation gradient more; a loop started afterwards on the same `state`
    from the same charges reads that answer back as its first cycle. flags: a
    list the state's flag entries are appended to. loop_kw: `equilibrate`'s
    (numerics, log, checkpoint).

    Returns a record of numbers: 'G_0', 'omega', 'emission'; on a dRPA ground
    state 'ground', the parts of G_0 (`reference_free_energy`), and 'cross',
    the cross term C (module docstring; zero on the reference's own energy);
    under 'equilibrium' and 'vertical' the 'term', its parts
    (`state_specific_parts`) and the diagnostics 'c2', 'c2_fit' (and 'c1',
    'c3'), with 'excitation' = omega + term + C and 'G' = G_0 + excitation;
    'density': the electrons moved and the
    norms over the cavity's sites of the potential of the unrelaxed density
    ('dv_unrelaxed'), of the relaxed one and of their difference;
    'nearest_state': the distance in energy to the nearest solved root of the
    same spin (None where one root was solved); 'root' (zero-based), 'spin',
    'linear_response', 'converged' (the reference's loop) and 'flags'. Every
    rank returns rank 0's numbers.
    """
    refuse_not_covered(ground, state, relaxed_density)
    require_field_lr(state, field)
    if ground_loop is None:
        # to its tolerances: Omega is first order in the charges it hands on
        ground_loop = equilibrate(ground, field, **loop_kw)
    operator = field.operator(ground_loop.q)
    drho_relaxed = None
    if relaxed_density:
        answer = state(*operator)
        omega, raised = answer.info['omega'], list(answer.info['flags'])
        drho_relaxed = answer.info['delta_density']
    else:
        omega, raised = state.excitation_in(*operator)
    if flags is not None:
        flags.extend(raised)
    mol, mf, chain = state.mol, state.mf, state.chain
    root, shared, solution = chain.follower.tracked(mol, mf)
    nocc = chain.nocc
    electron, hole = amplitude_blocks(solution.x[:, root], solution.y[:, root],
                                      nocc)
    x_mo, d, w_bare = bare_kernel_factors(chain, shared)
    a_e = auxiliary_density(x_mo, d, electron, slice(nocc, None))
    a_h = auxiliary_density(x_mo, d, hole, slice(0, nocc))
    dv = field.electronic_potential(
        chain.excitation_density(mol, mf, relaxed=False))
    density = {'electrons': float(np.trace(electron)),
               'dv_unrelaxed': float(np.linalg.norm(dv))}
    if relaxed_density:
        dv_relaxed = field.electronic_potential(drho_relaxed)
        half = np.asarray(mf.mo_coeff).T @ mol.intor_symmetric('int1e_ovlp')
        a_relaxed = auxiliary_density(x_mo, d, half @ drho_relaxed @ half.T,
                                      slice(None))[:, None]
        density.update(
            dv_relaxed=float(np.linalg.norm(dv_relaxed)),
            dv_difference=float(np.linalg.norm(dv_relaxed - dv)))

    g_0, parts = reference_free_energy(state, ground_loop)
    cross = 0.0
    if parts:
        if field.nsites:
            moved, more = state.ground_correction_in(
                field, ground_loop.q + moved_charges(field, shared.auxmol,
                                                     w_bare, a_e - a_h))
            cross = moved['correction'] - parts['ground']['correction']
            raised.extend(more)
            if flags is not None:
                flags.extend(more)
        parts['cross'] = float(cross)

    energies = {}
    for name, response in RESPONSE_OF.items():
        t = dressed_gauge(shared.auxmol, field.interaction(response))
        out = state_specific_parts(a_e, a_h, w_bare, t)
        out['c2'] = cavity_energy(field, dv, response)
        out['c2_fit'] = fitted_energy(a_e - a_h, t)
        if relaxed_density:
            out['c1'] = cavity_energy(field, dv_relaxed, response)
            out['c3'] = 0.5 * float(screened_reaction_field(a_relaxed, w_bare,
                                                            t)[0, 0])
        out['excitation'] = omega + out['term'] + cross
        energies[name] = out
    energies['equilibrium']['G'] = (g_0
                                    + energies['equilibrium']['excitation'])

    others = np.delete(np.asarray(solution.omega, float), root)
    nearest = (float(np.abs(others - solution.omega[root]).min())
               if others.size else None)
    return lockstep(dict(
        scheme=ONE_SHOT, spin=state.spin, root=int(root),
        linear_response=state.environment is not None,
        G_0=float(g_0), **parts, omega=float(omega),
        emission=float(omega + 2.0 * energies['equilibrium']['term']
                       - energies['vertical']['term'] + cross), **energies,
        density=density, nearest_state=nearest,
        converged=bool(ground_loop.converged),
        flags=sorted({f['flag'] for f in list(ground_loop.flags) + raised})))
