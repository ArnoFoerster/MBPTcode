"""Finite-difference nuclear derivatives of a fragment-diabatic matrix, for any
`FragmentMethod` (GW-BSE Tamm-Dancoff or full, ADC(2)): the test oracle.

The reference the analytic diabatic gradient (`src.gradients.fragment_diabatic`)
has to reproduce, in the role `nonadiabatic.derivative_couplings` plays for the
derivative coupling and `FiniteDifferenceGradient` for forces
(tests/test_fragment_diabatic.py, tests/test_fragment_adc2.py,
tests/test_protein_environment.py).

AT EVERY DISPLACED GEOMETRY EVERYTHING IS REDONE: the mean field, the
method's singles operator (quasiparticle energies and screening, or the
folded ADC(2) doubles), the fragment localization, the diabats and the
resolvent. Nothing is frozen, so the difference is the derivative of
the quantity as defined, localization response included. What is carried over
from the reference geometry is IDENTITY, not values:

* the localization starts from the reference's local orbitals transported to
  the displaced geometry and is matched to them orbital by orbital, so local
  orbital k is the same orbital on both sides (`FragmentOrbitals.from_mf`
  with `reference=`);
* each diabat's sign is fixed by its overlap with the reference diabat in that
  matched local basis, and a diabat that overlaps its reference by less than
  `DIABAT_OVERLAP_FLOOR` is refused rather than differenced;
* Omega_0 is the reference's, held fixed (an energy-dependent operator is
  built there).

`derivative_ladder` repeats the central difference over a ladder of steps and
Richardson-extrapolates; a localization that jumps between local maxima, or a
diabat that swaps, shows up there as a ladder that does not converge as h^2.
"""
import numpy as np

from src.Base.numerics.constants import DIABAT_OVERLAP_FLOOR, NUCLEAR_FD_STEP
from src.Base.geometry.geometry import displaced
from src.fragments.localization import FragmentOrbitals
from src.fragments.partition import FragmentPartition
from src.gradients.state_identity import mo_overlap, state_overlap
from src.properties.hessian import ladder_ratios
from src.properties.vibronic import project_coupling


def diabatic_matrix(method, fragments, sites, ct=None, omega0=None, mol=None,
                    mf=None, scheme='lowdin', reference=None, route='auto'):
    """FragmentPartition of `method`'s singles operator (a `FragmentMethod`)
    at one geometry.

    `reference`, a FragmentPartition at another geometry, fixes the local
    orbitals' identity, the diabats' signs and Omega_0 (see module docstring).
    """
    mol, mf = method.mean_field(mol, mf)
    omega0 = omega0 if reference is None else reference.omega0
    op, _ = method.singles(mol, mf, route=route, omega0=omega0)
    orbitals = FragmentOrbitals.from_mf(
        mf, fragments, scheme=scheme,
        reference=None if reference is None else reference.orbitals)
    part = FragmentPartition.build(op, orbitals, sites, ct, omega0=omega0)
    if reference is not None:
        _align(part, reference)
    return part


def _align(part, reference):
    """Flip the signs of `part`'s diabats to overlap the reference's positively.

    The overlap is the transported state overlap of the CANONICAL amplitudes
    (`state_identity.state_overlap`), not a dot product in the local basis:
    the fragment functional is nearly flat under rotations inside one
    fragment, so local orbitals of one fragment can rotate among themselves
    between geometries while the diabat, which depends only on the fragment
    subspaces, does not move.
    """
    ref_o, o = reference.orbitals, part.orbitals
    t = mo_overlap(ref_o.mol, ref_o.mo_coeff, o.mol, o.mo_coeff)
    xr, yr = reference.xy(reference.p_canonical())
    xc, yc = part.xy(part.p_canonical())
    ov = np.diag(state_overlap(t, o.nocc, xr, yr, xc, yc)[1:, 1:])
    if np.abs(ov).min() < DIABAT_OVERLAP_FLOOR:
        k = int(np.abs(ov).argmin())
        raise ValueError(
            f'diabat {part.labels[k]} overlaps its reference by only '
            f'{abs(ov[k]):.3f}: it has mixed with another state of its block '
            f'over this displacement. Shorten the step.')
    s = np.sign(ov)
    part.p_local = part.p_local * s
    part.y_local = part.y_local * s
    for name in ('a_pp', 'sigma', 'dsigma'):
        setattr(part, name, getattr(part, name) * np.outer(s, s))


#: what a point of `diabatic_derivative` keeps
POINT_MATRICES = ('a_pp', 'sigma', 'dsigma')


def diabatic_derivative(method, fragments, sites, direction, ct=None,
                        omega0=None, step=NUCLEAR_FD_STEP, scheme='lowdin',
                        reference=None, route='auto'):
    """Central difference of A_eff(Omega_0), A_PP and Sigma along `direction`.

    `direction` is a (natm, 3) Cartesian displacement in Bohr per unit step;
    the result is d/dlambda at lambda = 0 of the matrices at R0 + lambda *
    direction. With direction = e_(atom, axis) it is one column of the
    Cartesian gradient of every element.
    """
    direction = np.asarray(direction, float)
    mol0 = method.mol0
    if reference is None:
        reference = diabatic_matrix(method, fragments, sites, ct, omega0,
                                    scheme=scheme, route=route)
    # each point keeps its three matrices only: its partition (operator,
    # orbitals) and what the method holds of its geometry go before the next
    # point is built, so the - point costs what the + point did
    points = []
    for s in (1.0, -1.0):
        part = diabatic_matrix(method, fragments, sites, ct,
                               mol=displaced(mol0, s * step * direction),
                               scheme=scheme, reference=reference,
                               route=route)
        points.append({name: np.array(getattr(part, name))
                       for name in POINT_MATRICES})
        del part
        method.release_displaced()
    plus, minus = points
    out = {name: (plus[name] - minus[name]) / (2.0 * step)
           for name in POINT_MATRICES}
    out['a_eff'] = out['a_pp'] + out['sigma']
    out['step'] = step
    out['labels'] = reference.labels
    return out, reference


def derivative_ladder(method, fragments, sites, direction, ct=None, omega0=None,
                steps=None, scheme='lowdin', route='auto'):
    """Derivatives over a ladder of steps, and their Richardson extrapolation.

    steps default to (4, 2, 1, 0.5) x NUCLEAR_FD_STEP. Successive halvings of
    a central difference converge as h^2, so (4 D(h/2) - D(h)) / 3 removes the
    leading error; `ratio` is |D(h) - D(h/2)| / |D(h/2) - D(h/4)|, which is 4
    for a clean h^2 ladder and wanders when the localization or a diabat jumps.
    """
    steps = (tuple(NUCLEAR_FD_STEP * f for f in (4, 2, 1, 0.5))
             if steps is None else tuple(steps))
    reference = None
    ladder = []
    for h in steps:
        d, reference = diabatic_derivative(
            method, fragments, sites, direction, ct, omega0, step=h,
            scheme=scheme, reference=reference, route=route)
        ladder.append(d['a_eff'])
    ladder = np.array(ladder)
    rich = (4.0 * ladder[1:] - ladder[:-1]) / 3.0
    diffs = np.abs(np.diff(ladder, axis=0)).max(axis=(1, 2))
    ratio = ladder_ratios(diffs)
    return dict(steps=steps, a_eff=ladder, richardson=rich, ratio=ratio,
                labels=reference.labels, reference=reference)


def linear_vibronic_coupling(gradient, modes, masses):
    """The linear vibronic coupling model of the diabatic matrix.

    Returns E (n, n), the diabatic matrix at the reference geometry, and
    kappa (n, n, nmode), each element's gradient on the MASS-WEIGHTED normal
    modes (`vibronic.normal_modes`, `vibronic.project_coupling`): diagonal
    entries are the site and charge-transfer slopes, off-diagonal ones the
    coupling slopes (Koeppel, Domcke and Cederbaum, Adv. Chem. Phys. 57, 59
    (1984)). One reverse pass per element, n(n+1)/2 of them.
    """
    m = gradient.matrix()
    n = m.shape[0]
    kappa = np.zeros((n, n, modes.shape[1]))
    for a in range(n):
        for b in range(a, n):
            g, _ = gradient.element(a, b)
            kappa[a, b] = kappa[b, a] = project_coupling(g, modes, masses)
    return dict(energies=m.copy(), kappa=kappa,
                labels=list(gradient.partition.labels))
