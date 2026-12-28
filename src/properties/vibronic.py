"""Vibronic quantities from a potential-energy surface: normal modes,
Huang-Rhys factors, adiabatic gaps and the Marcus reorganization energy.

Everything here expands BOTH surfaces in the GROUND state's normal modes, which
is the displaced-oscillator model the effective-mode treatments in the TADF
literature use. Two independent routes to the Huang-Rhys spectrum are kept on
purpose: one needs a single excited-state gradient at the Franck-Condon point,
the other a full excited-state optimization, and the extent to which they agree
IS the measurement of how good the harmonic, unchanged-curvature approximation
is for that molecule.

The surfaces themselves are only ever touched through `PotentialEnergySurface`,
so the same routines serve a BSE@GW excitation, a dRPA ground state or a
downfolded active-space root.
"""
import numpy as np

from src.Base.geometry.body_frame import centred, kabsch_rotation
from src.Base.numerics.constants import (AMU_TO_ME, GEOM_OPT_CONV,
                                         HARTREE_TO_CM, HARTREE_TO_EV,
                                         IMAGINARY_MODE_ZERO_REL)
from src.Base.declaration import PhysicsMismatch
from src.Base.numerical_flags import flag
from src.Base.geometry.geometry import molecule_at
from src.environments.pcm_derivatives import require_pyscf_pcm_hessian_fits
from src.gradients.isdf_mean_field import refuse_isdf_jk_gradient
from src.Base.numerics.numerics import (numerics_identity, require_same_identity,
                                        stamp_of)
from src.properties.optimize import (cartesian_hessian, relax,
                                     translation_rotation_basis)
from src.properties.franck_condon import require_vibrational_modes
from src.properties.spin_orbit import slope_from_squares
from src.gradients.surface import evaluate, surface_mean_field
from src.gradients.surface import provides


def normal_modes(mf, mol=None, hess=None, project=True, isotope_avg=True):
    """Ground-state harmonic analysis: (omega, modes, masses, hess).

    `omega` in Hartree (atomic frequency units), `modes` are the columns of the
    MASS-WEIGHTED eigenvectors, (3N, nmode), orthonormal. Imaginary frequencies
    come back NEGATIVE, which is how a saddle point announces itself; nothing
    downstream is meaningful at one.

    The Hessian is pyscf's analytic ground-state one, which is what the
    Huang-Rhys factors are defined against: the standard displaced-oscillator
    model expands BOTH surfaces in the GROUND state's modes.

    isotope_avg: use isotope-AVERAGED atomic masses (default), matching
        `pyscf.hessian.thermo.harmonic_analysis` and every other package's
        default. The alternative is the most abundant isotope, which is lighter
        and raises every frequency -- by up to 11.8 cm^-1 on formaldehyde/
        cc-pVDZ, which is small but entirely systematic and would quietly
        offset any comparison. Pass False only for a specific isotopologue, and
        then use the same masses for the displacement projection.
    """
    mol = mf.mol if mol is None else mol
    if hess is None:
        # pyscf's Hessian differentiates the FITTED interaction TWICE, and on
        # an ISDF mean field it knows nothing of the interpolation -- the same
        # defect the gradient guard exists for, one derivative further. The
        # force constants would be those of a different functional, and the
        # softest modes, which carry the largest Huang-Rhys factors, are the
        # ones that suffer most.
        refuse_isdf_jk_gradient(mf, 'the analytic Hessian')
        require_pyscf_pcm_hessian_fits(mf)
        hess = mf.Hessian().kernel()
    n = mol.natm
    h = cartesian_hessian(hess, n)
    h = 0.5 * (h + h.T)
    masses = np.asarray(mol.atom_mass_list(isotope_avg=isotope_avg)) * AMU_TO_ME
    w = np.repeat(masses, 3) ** -0.5
    hm = h * w[:, None] * w[None, :]
    if project:
        tr = translation_rotation_basis(mol.atom_coords(), masses)
        # mass-weight the rigid-body basis, then re-orthonormalize
        tr = tr / w[None, :]
        q, _ = np.linalg.qr(tr.T)
        p = np.eye(3 * n) - q @ q.T
        hm = p @ hm @ p
    ev, vec = np.linalg.eigh(hm)
    keep = np.argsort(-np.abs(ev))[:3 * n - (len(tr) if project else 0)]
    keep = np.sort(keep)
    omega = np.sign(ev[keep]) * np.sqrt(np.abs(ev[keep]))
    order = np.argsort(omega)
    return omega[order], vec[:, keep][:, order], masses, h


def imaginary_modes(omega):
    """Indices of the imaginary modes among `normal_modes`' omega (Hartree,
    imaginary negative): those whose eigenvalue omega |omega| lies below
    -IMAGINARY_MODE_ZERO_REL times the largest |omega|^2. A smaller negative
    one is a numerical zero of the Hessian, not a saddle."""
    omega = np.asarray(omega, float)
    if omega.size == 0:
        return np.zeros(0, dtype=int)
    ev = omega * np.abs(omega)
    return np.flatnonzero(ev < -IMAGINARY_MODE_ZERO_REL * np.abs(ev).max())


def mode_curvatures(omega, modes, masses):
    """Ha/Bohr^2: the curvature of the energy along each normal mode's
    Cartesian displacement, k_p = omega_p |omega_p| / (l_p^T M^-1 l_p) for
    the mass-weighted mode l_p (`normal_modes`), x_p = M^-1/2 l_p. Its sign is
    the mode's, so a count and a curvature read off one analysis agree."""
    inv = np.repeat(1.0 / np.asarray(masses, float), 3)
    modes = np.asarray(modes, float)
    omega = np.asarray(omega, float)
    return omega * np.abs(omega) / np.einsum('pk,p,pk->k', modes, inv, modes)


def rotation_force(hess, coords):
    """(natm, 3), Ha/Bohr: the force of a rotation-invariant energy that its
    Cartesian Hessian `hess` at `coords` carries in its rigid rotations.
    Differentiating sum_i g_i . (e x R_i) = 0 gives (H r_e)_j = e x g_j for
    the rotation r_e about e, so g_j = -1/2 sum_k e_k x (H r_k)_j over the
    three axes (a translation in r_e is a null vector of H). Zero at a
    stationary point; read off the Hessian alone, so every route has it.

    A continuum's energy is not rotation-invariant: the sites of its cavity
    keep their directions in space when the molecule turns. What this reads
    off such a Hessian misses the force, in either direction, by what turning
    costs (up to 7e-4 Ha/Bohr on formaldehyde in water)."""
    coords = np.asarray(coords, float).reshape(-1, 3)
    n = len(coords)
    h = cartesian_hessian(hess, n)
    h = 0.5 * (h + h.T)
    c = coords - coords.mean(axis=0)
    g = np.zeros((n, 3))
    for k in range(3):
        e = np.zeros(3)
        e[k] = 1.0
        hr = (h @ np.cross(e, c).reshape(-1)).reshape(n, 3)
        g -= 0.5 * np.cross(e, hr)
    return g


#: `ground_mode_check`'s force where the energy is not rotation-invariant and
#: nobody computed its force
UNKNOWN = 'unknown'


def ground_mode_check(hess, coords, omega, modes, masses, force=None):
    """The one analysis a Hessian at R0 is judged by: its normal modes'
    (`normal_modes`, Eckart frame) imaginary count (`imaginary_modes`) and the
    curvature of each along its Cartesian displacement (`mode_curvatures`,
    zero for a numerical zero), whose lowest is negative exactly when a mode
    is counted; and whether R0 is
    a stationary point of the Hessian's energy (its force at most
    GEOM_OPT_CONV['opt_grad_max']). force: that energy's gradient at
    `coords` (natm, 3); None for a rotation-invariant energy, whose Hessian
    holds it (`rotation_force`); UNKNOWN for an energy in a medium whose
    force was not computed. At a point that is not stationary, the rigid
    rotations couple to the internal modes through the force, so the softest
    modes' signs are not a property of a minimum or a saddle.

    {'saddle' (any imaginary mode), 'negative_modes', 'imaginary' (their
    indices), 'lowest_curvature' (Ha/Bohr^2), 'mode' (natm, 3, its unit
    Cartesian displacement), 'stationary' (None: not known), 'force_max'
    (Ha/Bohr, None: not known), 'rotation_force_max' (Ha/Bohr),
    'stationary_bar'}."""
    coords = np.asarray(coords, float).reshape(-1, 3)
    imag = imaginary_modes(omega)
    k = mode_curvatures(omega, modes, masses)
    # a numerical zero (`imaginary_modes`' bar) has no curvature of either
    # sign: zero, so the lowest is negative exactly when a mode is counted
    ev = np.asarray(omega, float) * np.abs(np.asarray(omega, float))
    zero = np.abs(ev) <= IMAGINARY_MODE_ZERO_REL * np.abs(ev).max()
    k = np.where(zero, 0.0, k)
    low = int(np.argmin(k))
    x = (np.asarray(modes, float)[:, low]
         * np.repeat(np.asarray(masses, float), 3) ** -0.5)
    turned = float(np.abs(rotation_force(hess, coords)).max())
    if force is None:
        g = turned
    elif isinstance(force, str):
        g = None
    else:
        g = float(np.abs(np.asarray(force, float)).max())
    bar = float(GEOM_OPT_CONV['opt_grad_max'])
    return {'saddle': bool(imag.size), 'negative_modes': int(imag.size),
            'imaginary': [int(p) for p in imag],
            'lowest_curvature': float(k[low]),
            'mode': (x / np.linalg.norm(x)).reshape(coords.shape),
            'stationary': None if g is None else bool(g <= bar),
            'force_max': g, 'rotation_force_max': turned,
            'stationary_bar': bar}


def ground_mode_words(check):
    """What `ground_mode_check` found, in the words a log line and a refusal
    use: the count and the lowest curvature, and that R0 is not a stationary
    point where it is not."""
    out = (f'{check["negative_modes"]} imaginary modes at R0, lowest '
           f'curvature {check["lowest_curvature"]:.2e} Ha/Bohr^2 along its '
           f'mode')
    if check['stationary'] is None:
        out += ('; whether R0 is a stationary point of the Hessian\'s energy '
                'is not known: the force was not computed')
    elif not check['stationary']:
        out += (f'; R0 is not a stationary point of the Hessian\'s energy '
                f'(force max '
                f'{check["force_max"]:.2e} Ha/Bohr, above '
                f'{check["stationary_bar"]:.1e}): its rotations couple to the '
                f'internal modes through that force, and a soft mode\'s sign '
                f'there marks neither a minimum nor a saddle')
    return out


def flag_ground_modes(check):
    """Warn, and flag 'hess_imaginary_at_r0', where `ground_mode_check` counted
    an imaginary mode at R0; {flag: message}, empty where it counted none.

    R0 is the geometry the run declares (`--r0 input`: the input structure as
    it is, often another method's or another state's), so a negative
    curvature there is a property of that geometry on this energy, not a
    failed computation: the Hessian is kept as computed and the stage goes on.
    What reads its modes decides for itself: a rate's displaced-oscillator
    bath refuses an imaginary mode where it is built
    (`franck_condon.require_vibrational_modes`), and a walk that takes the
    file as data takes it as it is."""
    if not check['negative_modes']:
        return {}
    what = ('a saddle point of the Hessian\'s energy' if check['stationary']
            else 'not a minimum of the Hessian\'s energy')
    message = (f'{ground_mode_words(check)}: R0 is {what}. The Hessian is '
               f'kept as computed; a rate built on these modes refuses the '
               f'imaginary one where its bath is built')
    flag('hess_imaginary_at_r0', message, RuntimeWarning, stacklevel=3)
    return {'hess_imaginary_at_r0': message}


def huang_rhys_from_gradient(grad, omega, modes, masses):
    """S_k from the excited-state gradient at the GROUND-state minimum.

    The linear-coupling (vertical) model: expand the excited surface to first
    order at the Franck-Condon point and give it the ground state's curvature.
    In mass-weighted normal coordinates with the gradient projection g_k,

        Delta q_k = -g_k / omega_k^2,   S_k = g_k^2 / (2 omega_k^3)

    ONE gradient and one Hessian, no excited-state optimization -- which is the
    whole reason to have it: it gives spectra and reorganization energies for
    systems too large to relax, and it is the version the effective-mode
    treatments in the TADF literature use.
    """
    gk = project_coupling(grad, modes, masses)        # d/dq = M^-1/2 d/dx
    require_vibrational_modes(omega, 'huang_rhys_from_gradient')
    return gk ** 2 / (2.0 * omega ** 3), gk


def project_coupling(d_cart, modes, masses):
    """d_k, a Cartesian derivative coupling on the MASS-WEIGHTED normal modes.

    The same projection `huang_rhys_from_gradient` makes of a gradient, because
    a derivative coupling is the same kind of object -- one d/dR per Cartesian
    component -- and d/dq = M^-1/2 d/dx.

    The result is in mass-weighted units, 1/(Bohr sqrt(m_e)); multiplying by
    sqrt(omega_k) makes it the Hartree coupling of a one-quantum channel, which
    is what `rates.internal_conversion_rate` does.
    """
    w = np.repeat(np.asarray(masses), 3) ** -0.5
    return modes.T @ (np.asarray(d_cart, float).ravel() * w)


def displace_along_mode(mol0, modes, masses, omega, k, dq):
    """`mol0` displaced by a dimensionless step `dq` along mode `k`.

    The inverse of the projection `huang_rhys_from_displacement` reads a
    geometry with: x = M^-1/2 L_k Q_k, Q_k = q_k / sqrt(omega_k), so that
    `dq` is in the same dimensionless normal coordinate (<1|q|0> = 1/sqrt 2)
    a Franck-Condon or Herzberg-Teller expansion is written in.
    """
    w = np.repeat(np.asarray(masses), 3) ** -0.5
    dx = (modes[:, k] * w).reshape(-1, 3) * (dq / np.sqrt(omega[k]))
    return molecule_at(mol0, mol0.atom_coords() + dx)


def huang_rhys_from_displacement(mol_gs, mol_ex, omega, modes, masses):
    """S_k from two optimized geometries, projected on the ground-state modes.

    The adiabatic route: S_k = omega_k (Delta q_k)^2 / 2 with Delta q the
    mass-weighted displacement between minima. It costs an excited-state
    optimization that `huang_rhys_from_gradient` does not, and in exchange it
    is not limited to first order in the displacement -- so the two AGREEING is
    evidence that the linear model holds for this state, and their disagreeing
    is a measurement of the anharmonicity/curvature change rather than a bug.

    The two geometries must be in the same orientation; the caller is
    responsible for that (`align_to` does it).
    """
    dx = (np.asarray(mol_ex.atom_coords()) - np.asarray(mol_gs.atom_coords())).ravel()
    dq = dx * np.repeat(np.asarray(masses), 3) ** 0.5   # q = M^1/2 x
    return huang_rhys_of(modes.T @ dq, omega, 'huang_rhys_from_displacement')


def huang_rhys_of(dqk, omega, where):
    """(S_k, dq_k): S_k = omega_k dq_k^2 / 2 of a displacement dq_k on the
    mass-weighted modes, whatever coordinates measured it (Cartesian here,
    curvilinear in `curvilinear`); an imaginary mode is refused at `where`
    (`franck_condon.require_vibrational_modes`)."""
    require_vibrational_modes(omega, where)
    return omega * dqk ** 2 / 2.0, dqk


def align_to(mol_ref, mol_move, return_rotation=False):
    """`mol_move` rigidly superposed on `mol_ref` (mass-weighted Kabsch).

    A displacement projected on normal modes is meaningless until this is done:
    an optimizer is free to translate and rotate, those directions were
    projected out of the modes, and what leaks through shows up as spurious
    displacement along the softest modes -- exactly the ones with the largest
    Huang-Rhys factors.

    return_rotation also gives the (3, 3) matrix, which anything ELSE computed
    at the moved geometry needs: a gradient or a derivative coupling is a
    vector per atom in ITS OWN frame, and projecting it on the reference's
    modes without the same rotation silently mixes the components.
    """
    m = np.asarray(mol_ref.atom_mass_list(isotope_avg=True))
    a = np.asarray(mol_ref.atom_coords())
    b = np.asarray(mol_move.atom_coords())
    ca = (m[:, None] * a).sum(0) / m.sum()
    rot = kabsch_rotation(b, a, weights=m)
    out = molecule_at(mol_move, centred(b, m) @ rot + ca)
    return (out, rot) if return_rotation else out


def reorganization_from_huang_rhys(s, omega):
    """lambda = sum_k S_k hbar omega_k, in Hartree.

    The sum rule that ties the two halves together. Computed independently, a
    Huang-Rhys spectrum and a relaxation energy must satisfy it, so it is a
    gate and not a definition -- `vibronic_analysis` checks it.
    """
    require_vibrational_modes(omega, 'reorganization_from_huang_rhys')
    return float((np.asarray(s) * omega).sum())


def relax_state(surface, mol=None, engine='auto', **kw):
    """Relax one state and return everything the vibronic analysis needs.

    The record is built on the surface's OWN mean field: the optimizer stepped
    on that one, and `scf_factory`'s carries no environment, so a solvated
    record would report the bare energy of a geometry relaxed in the continuum.

    The energies are the last surface's. After a refreeze the walk ended on a
    surface whose conventions were rebuilt at the minimum (`final_surface`),
    and the energy there is the route's own at that geometry; the surface
    frozen at the start is another surface, and off a walk that moved far its
    energy at the minimum carries the drift of its conventions. `surface` in
    the record is the one the energies were read on.
    """
    mol_opt, info = relax(surface, mol, engine=engine, **kw)
    final = info.pop('final_surface', surface)
    mf = surface_mean_field(final, mol_opt)
    # An excited surface carries its excitation energy alongside the total,
    # both off ONE forward pass: its `energy` is (E_0 + Omega, ..., Omega). A
    # ground-state one has none, and reporting a zero there would read as a
    # degeneracy.
    excited = provides(final, 'energy')
    energies = final.energy(mol_opt, mf) if excited else None
    record = {'mol': mol_opt, 'mf': mf,
              'e_total': (energies[0] if excited
                          else final.total_energy(mol_opt, mf)),
              'e_scf': float(mf.e_tot), 'info': info, 'surface': final}
    if excited:
        record['omega'] = energies[-1]
    # WHAT WAS RELAXED, carried with the number. A surface built through
    # `potential_energy_surface` knows which functional its E_0 is and which
    # realization computed it; one built by hand does not, and None is how the
    # record says so rather than implying a default nobody declared.
    record['physics'] = getattr(final, 'physics', None)
    record['realization'] = getattr(final, 'realization', None)
    # the numerics the energies were computed on, which a seam that differences
    # two records checks (`adiabatic_gap`, `reorganization`)
    record['numerics_identity'] = numerics_identity(final)
    return record


def energy_at(surface, mol):
    """A state's TOTAL energy at someone else's geometry -- the off-diagonal
    entries of a four-point reorganization scheme.

    On the surface's own mean field, since a Marcus lambda is a difference of
    two of these and an environment that entered one and not the other would
    show up as reorganization.
    """
    return surface.total_energy(mol, surface_mean_field(surface, mol))


def adiabatic_gap(state_a, state_b):
    """E_a(R_a) - E_b(R_b) in Hartree: the ADIABATIC gap between two relaxed
    states, each at its own minimum.

    For Delta-E_ST pass (singlet, triplet). This is the quantity a TADF rate
    depends on exponentially, and it is NOT the vertical gap: the two states
    relax by different amounts, so the ground-state energy does not cancel and
    both surfaces have to be carried in full (which is why a surface reports
    E_0 + Omega rather than Omega).

    REFUSES two records whose declared physics cannot be differenced: E_0 is
    carried in full by both, so a mean-field E_0 on one side and
    E_HF + E_c^dRPA on the other is 6.3 eV of correlation energy on water that
    only one side has. Two records that carry no declaration -- a hand-built
    surface, a toy -- are differenced as they always were: this module records
    and refuses nothing it cannot check.

    REFUSES two records stamped with different numerics (`NumericsMismatch`):
    the two minima are on two surfaces, and a gap between two grids, tolerances
    or quadratures is partly a difference of them.
    """
    physics_a, physics_b = state_a.get('physics'), state_b.get('physics')
    if (physics_a is not None and physics_b is not None
            and not physics_a.comparable_with(physics_b)):
        raise PhysicsMismatch(physics_a, physics_b)
    require_same_identity(stamp_of(state_a), stamp_of(state_b),
                          'adiabatic gap')
    return state_a['e_total'] - state_b['e_total']


def reorganization(surface_target, state_from, state_target):
    """Marcus lambda for a transition INTO `surface_target`'s state, in Hartree.

        lambda = E_target(R_from) - E_target(R_target)

    the energy the accepting state sheds relaxing from the donor's geometry to
    its own. `state_from` and `state_target` are `relax_state` records; the
    geometries must already be relaxed, and the target surface must be the one
    that produced `state_target`.

    The four-point total, used when both surfaces reorganize, is this plus its
    mirror with donor and acceptor exchanged; the literature is not consistent
    about which of the two, or their average, is called lambda, so this returns
    the ONE-WAY quantity and leaves the convention to the caller.
    """
    # the donor record gives a geometry only; the target's energy at its own
    # minimum is differenced against the surface's, so those two must agree
    require_same_identity(numerics_identity(surface_target),
                          stamp_of(state_target), 'reorganization')
    return energy_at(surface_target, state_from['mol']) - state_target['e_total']


#: The four energies of the four-point scheme: state a or b, at a's or b's
#: geometry.
FOUR_POINT_KEYS = ('a_at_a', 'a_at_b', 'b_at_a', 'b_at_b')


def reorganization_four_point(surface_a=None, surface_b=None, mol_a=None,
                              mol_b=None, state_a=None, state_b=None,
                              energies=None, lambda_outer=None,
                              outer_surfaces=None):
    """Four-point reorganization energy between states a and b, in Hartree.

        lambda_a = E_a(R_b) - E_a(R_a)    a relaxing from b's geometry
        lambda_b = E_b(R_a) - E_b(R_b)    b relaxing from a's geometry
        lambda_inner = lambda_a + lambda_b

    (Nelsen, Blackstock and Kim, J. Am. Chem. Soc. 109, 677 (1987)), for a
    neutral a and its ion b, say. Each energy is evaluated on its state's own
    surface (`energy_at`, on the surface's own mean field), or TAKEN AS GIVEN
    from `energies` -- {'a_at_a', 'a_at_b', 'b_at_a', 'b_at_b'} -- which is how
    a geometry no quasiparticle surface reaches enters: the ring-opened
    radical anion of a carbonate relaxes on a UKS-PCM surface
    (`MeanFieldSurface` in the continuum), and its energies and geometry come
    from there. A given energy is used as it is, never re-evaluated.

    state_a, state_b: `relax_state` records; they supply the geometries and
        the two diagonal energies.
    mol_a, mol_b: the geometries, when there is no record.
    lambda_outer: the solvent's (outer-sphere) reorganization, given; or
    outer_surfaces: (vertical, equilibrium) surfaces of the CHARGED state --
        the same surface with `equilibrium=False` and `True` -- whose
        difference at R_b is lambda_s = -Delta E_ss >= 0, the slow
        polarization's relaxation around the new charge.

    Returns {'lambda_a', 'lambda_b', 'lambda_inner', 'lambda_outer',
    'lambda', 'energies', 'sources'}; 'lambda' = inner + outer is the
    `lambda_total` of `rates.marcus_rate`, and 'lambda_outer' the
    `lambda_classical` of `franck_condon.fc_weighted_dos` when the inner modes are
    treated quantum mechanically.
    """
    mols = {'a': mol_a if mol_a is not None else (state_a or {}).get('mol'),
            'b': mol_b if mol_b is not None else (state_b or {}).get('mol')}
    surfaces = {'a': surface_a, 'b': surface_b}
    given = dict(energies or {})
    unknown = set(given) - set(FOUR_POINT_KEYS)
    if unknown:
        raise ValueError(f'unknown four-point energies {sorted(unknown)}; the '
                         f'keys are {FOUR_POINT_KEYS}')
    for name, record in (('a', state_a), ('b', state_b)):
        if record is not None:
            given.setdefault(f'{name}_at_{name}', record['e_total'])
    out, sources = {}, {}
    for key in FOUR_POINT_KEYS:
        state, _, geometry = key.partition('_at_')
        if key in given:
            out[key], sources[key] = float(given[key]), 'given'
            continue
        if surfaces[state] is None or mols[geometry] is None:
            raise ValueError(
                f'{key}: neither given nor computable -- it needs '
                f'surface_{state} and the geometry of state {geometry}')
        out[key] = float(energy_at(surfaces[state], mols[geometry]))
        sources[key] = 'surface'
    if lambda_outer is not None and outer_surfaces is not None:
        raise ValueError('lambda_outer and outer_surfaces both given; pass one')
    outer, sources['lambda_outer'] = 0.0, None
    if lambda_outer is not None:
        outer, sources['lambda_outer'] = float(lambda_outer), 'given'
    elif outer_surfaces is not None:
        if mols['b'] is None:
            raise ValueError('outer_surfaces needs the geometry of state b')
        vertical, equilibrium = outer_surfaces
        outer = (energy_at(vertical, mols['b'])
                 - energy_at(equilibrium, mols['b']))
        sources['lambda_outer'] = 'surface'
    lambda_a = out['a_at_b'] - out['a_at_a']
    lambda_b = out['b_at_a'] - out['b_at_b']
    return {'lambda_a': lambda_a, 'lambda_b': lambda_b,
            'lambda_inner': lambda_a + lambda_b, 'lambda_outer': outer,
            'lambda': lambda_a + lambda_b + outer, 'energies': out,
            'sources': sources}


def vibronic_analysis(surface, state, mol_gs, mf_gs, hess=None, top=8,
                      verbose=True):
    """Huang-Rhys factors by BOTH routes, plus the sum rule that ties them.

    Returns a dict with `s_gradient` (linear coupling at the ground-state
    minimum), `s_displacement` (from the relaxed excited geometry),
    `lambda_gradient` / `lambda_displacement` (their sum rules) and
    `lambda_relaxation` (the energy actually released relaxing the excited
    state, computed with no reference to modes at all).

    THE GATE IS `lambda_relaxation` AGAINST `lambda_gradient`. Both are energies
    in Hartree and they are computed by completely different routes -- one is a
    difference of two total energies, the other a sum over sum_k S_k hbar
    omega_k built from a gradient and a Hessian. They agree only to the extent
    that the excited surface is harmonic with the ground state's curvature,
    which is exactly the approximation the effective-mode TADF treatments make.
    Their ratio is therefore not a bug report; it is the measurement of how good
    that approximation is for this molecule.

    One mean field per surface. The Franck-Condon gradient and the vertical
    energy are `surface`'s own at `mol_gs` (`evaluate`, on the mean field the
    surface itself builds, `surface_mean_field`), the one `relax_state` read
    `state['e_total']` on; in a continuum the caller's `mf_gs` is another mean
    field, and on water/STO-3G in PCM(water) lambda_relaxation taken across
    the two is their 0.16 eV solvation difference. `mf_gs` and `hess` define
    the ground state's modes alone.
    """
    omega, modes, masses, hess = normal_modes(mf_gs, mol_gs, hess=hess)
    # Through the boundary every property routine hands a geometry across, so
    # the Franck-Condon force is rank 0's on every rank of a distributed run;
    # on the surface's own mean field, the one `relax_state` read
    # `state['e_total']` on.
    g_fc, e_vert, _ = evaluate(surface, mol_gs)
    s_grad, gk = huang_rhys_from_gradient(g_fc, omega, modes, masses)
    aligned = align_to(mol_gs, state['mol'])
    s_disp, dqk = huang_rhys_from_displacement(mol_gs, aligned, omega, modes,
                                               masses)
    lam_g = reorganization_from_huang_rhys(s_grad, omega)
    lam_d = reorganization_from_huang_rhys(s_disp, omega)
    lam_relax = e_vert - state['e_total']

    out = {'omega_cm': omega * HARTREE_TO_CM, 's_gradient': s_grad,
           's_displacement': s_disp, 'gk': gk, 'dqk': dqk,
           'lambda_gradient': lam_g, 'lambda_displacement': lam_d,
           'lambda_relaxation': float(lam_relax),
           'effective_mode_cm': float((s_grad * omega).sum()
                                      / max(s_grad.sum(), 1e-30)
                                      * HARTREE_TO_CM),
           'total_S': float(s_grad.sum())}
    if verbose:
        print(f'  lambda: relaxation {lam_relax * HARTREE_TO_EV:.4f} eV | '
              f'sum-rule(gradient) {lam_g * HARTREE_TO_EV:.4f} eV | '
              f'sum-rule(displacement) {lam_d * HARTREE_TO_EV:.4f} eV')
        print(f'  total S = {out["total_S"]:.3f}, effective mode = '
              f'{out["effective_mode_cm"]:.0f} cm-1')
        idx = np.argsort(-s_grad)[:top]
        print(f'  {"mode/cm-1":>10s} {"S (grad)":>10s} {"S (disp)":>10s}')
        for i in idx:
            print(f'  {omega[i] * HARTREE_TO_CM:10.1f} {s_grad[i]:10.4f} '
                  f'{s_disp[i]:10.4f}')
    return out


def promoting_mode_couplings(mol0, omega, modes, masses, soc_at, i, j, dq):
    """|dV_ij/dq_k| in Hartree, every real ground-state mode, Herzberg-Teller.

    The correction Samanta, Kim, Coropceanu and Bredas, J. Am. Chem. Soc.
    139, 4042 (2017) carry beside the Condon term: for an El-Sayed-forbidden
    pair the vertical <S_I|H_SO|T_J> is near zero and the rate is carried
    instead by the derivative along a mode that lends the pair the symmetry
    it lacks.

    soc_at: mol -> the (n_s + 1, n_t) socme table `spin_orbit_couplings`
    returns, so this function owns no electronic-structure route and works
    on any of them; `i`, `j` index that table (i = 0 is the ground state
    row). `omega`, `modes`, `masses` are `normal_modes`'s, and
    `displace_along_mode` reads the dimensionless step `dq` (the UISC
    protocol's is UISC_DQ).

    |V| is differenced through V^2 (`slope_from_squares`): a central
    difference of the modulus is zero for a Condon-forbidden pair.

    Returns (v0, modes): the Condon term |V_ij(mol0)| in Hartree -- read
    here rather than left for the caller to recompute -- and a list of
    (mode index, omega_k in Hartree, |dV/dq_k| in Hartree) over every mode.
    An imaginary omega_k is not a displacement direction at a minimum and
    is refused (`require_vibrational_modes`).
    """
    require_vibrational_modes(omega, 'promoting_mode_couplings')
    v0 = float(soc_at(mol0)[i, j])
    out = []
    for k in range(modes.shape[1]):
        v_pm = [float(soc_at(displace_along_mode(mol0, modes, masses, omega,
                                                  k, sign * dq))[i, j])
               for sign in (+1, -1)]
        out.append((k, float(omega[k]),
                    slope_from_squares(v_pm[0] ** 2, v_pm[1] ** 2, v0 ** 2,
                                       dq)))
    return v0, out
