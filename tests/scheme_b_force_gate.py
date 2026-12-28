"""The scheme-B force gate shared by the test_photophysics_scheme_b_forces*
files (one file per mean field and molecule, so each fits CI's per-file
limit): the force of one arm on the stage pipeline's own scheme-B surface
(`Run.loop_surface`) against five-point differences of the surface's energy
along a random direction on the same surface (h = H), within FORCE_BAR.
"""
import numpy as np

from src.Base.geometry.geometry import molecule_at
from tests.photophysics_cases import (FORMALDEHYDE, SCHEME_B_RUN, WATER_AUG,
                                      declaration, run_in, scf_route)

#: each loop's G settles to ~1e-13 Ha only on an SCF converged to a gradient
#: of 1e-12 (at 1e-10 it moves by up to 2e-11 Ha from cycle to cycle, which
#: the differences below carry at 18 / (12 h) ~ 750 times); the charges of the
#: noneq singlet's first loop shrink by ~0.88 a cycle below 1e-8 e and reach
#: 1e-9 e, not 1e-10 e, within the loop's cycle cap
TIGHT = ('--scf-conv-tol', '1e-12', '--scf-grad-tol', '1e-12',
         '--loop-tol-q', '1e-9', '--loop-tol-energy', '1e-12')
H = 2e-3
FORCE_BAR = 1e-8


def arm(scheme, kernel, tmp_path):
    """The declaration's options of one arm: the scheme (and its relaxed
    states' solvation), and the kernel (a full-BSE run declares the
    Tamm-Dancoff T1 minimum, here the input geometry)."""
    out = ['--solvent-scheme', scheme, '--relaxed-solvation',
           'nonequilibrium' if 'noneq' in scheme else 'equilibrium']
    if kernel == 'full':
        xyz = tmp_path / 'tda_t1.xyz'
        xyz.write_text('3\nwater\n' + WATER_AUG[3].replace('; ', '\n') + '\n')
        out += ['--tda-t1-minimum', str(xyz)]
    return out


#: (scheme, kernel, state) of every arm's force gate: scheme B in and out of
#: equilibrium (the walk on G_neq(X | S0)), with and without the singlets'
#: linear response, on the Tamm-Dancoff and the full BSE
ARMS = [('scheme-b-eq', 'tda', 'S0'), ('scheme-b-eq', 'tda', 'singlet'),
        ('scheme-b-eq', 'tda', 'triplet'), ('scheme-b-eq', 'full', 'singlet'),
        ('scheme-b-eq', 'full', 'triplet'), ('scheme-b-eq-bare', 'tda', 'singlet'),
        ('scheme-b-noneq', 'tda', 'singlet'), ('scheme-b-noneq', 'tda', 'triplet')]
#: the same gate on the ISDF-K mean field (its fit frozen on the surface's
#: first geometry): G_eq of S0, S1 and T1, and G_neq(S1 | S0), whose force
#: holds the response of S0's loop on that mean field
ISDF_ARMS = [('scheme-b-eq', 'tda', 'S0'), ('scheme-b-eq', 'tda', 'singlet'),
             ('scheme-b-eq', 'tda', 'triplet'),
             ('scheme-b-noneq', 'tda', 'singlet')]


#: Formaldehyde aug-cc-pVDZ, the AO-product fit on 900 points (as WATER_AUG
#: follows SCHEME_B_RUN on the command line)
FORMALDEHYDE_AUG = ('--system', 'formaldehyde', '--atom', FORMALDEHYDE,
                    '--basis', 'aug-cc-pvdz', '--pivot-points', '900')
#: the systems of the gate and their ISDF-K pivot counts
SYSTEMS = {'water': (WATER_AUG, 600), 'formaldehyde': (FORMALDEHYDE_AUG, 900)}
#: formaldehyde's arms, on the DF mean field
FORMALDEHYDE_ARMS = [('scheme-b-eq', 'tda', 'S0'), ('scheme-b-eq', 'tda', 'singlet'),
                     ('scheme-b-eq', 'tda', 'triplet'),
                     ('scheme-b-noneq', 'tda', 'singlet')]



def force_gate(tmp_path, system, route, scheme, kernel, kind, extra=(),
               bar=FORCE_BAR):
    """The force of `kind` on `system`'s scheme-B surface (`route`: 'df' or
    'isdf', the arm `scheme`, `kernel`; `extra` further command-line options)
    against the differences of its energy: asserts they agree within `bar`."""
    options = [o for o in SCHEME_B_RUN if kernel == 'tda' or o != '--tda']
    molecule, points = SYSTEMS[system]
    run = run_in(tmp_path, declaration(*options, *molecule, *TIGHT,
                                       *scf_route(route, points),
                                       *arm(scheme, kernel, tmp_path), *extra))
    mol = run.mol_in
    surface = run.loop_surface(kind, mol, 'force gate')
    gradient = surface.total_gradient(mol)[0]
    direction = np.random.default_rng(7).standard_normal(gradient.shape)
    direction /= np.linalg.norm(direction)

    def g(step):
        return surface.total_energy(molecule_at(
            mol, mol.atom_coords() + step * direction))
    fd = (-g(2 * H) + 8 * g(H) - 8 * g(-H) + g(-2 * H)) / (12 * H)
    analytic = float((gradient * direction).sum())
    print(f'{system} {route} {scheme} {kernel} {kind}: dG/dx.u {analytic:.12f}, differences '
          f'{fd:.12f}, |diff| {abs(analytic - fd):.2e} Ha/Bohr')
    assert abs(analytic - fd) < bar
