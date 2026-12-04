"""The ISDF-K mean field's energy and orbital energies are smooth along a
bond stretch on an augmented basis.

Formaldehyde, aug-cc-pVDZ, LRC-wPBEh, ISDF-K on the G3 grid, the walks'
mean-field factory (`Run.factory`), along the C=O stretch (O z) at
STEP Bohr: the second differences of E_KS and of the O 1s orbital energy at
three neighbouring points agree to SPREAD_BAR_E and ABS_BAR_EPS. Exchange
fitted in the -jkfit metric on the -ri grid rows is not: the core block of
that fit is poorly sampled, and as the other atoms' points move against the
oxygen core the fit redistributes its weight, so O 1s makes a 4 meV V over
1e-3 Bohr, E_KS's curvature swings between -153 and +629 Ha/Bohr^2, and an
excited state's energy, which reads the orbital energies at first order,
ripples with it (its force follows the ripple exactly; a walk with steps of
1e-4 Bohr sees a force that jumps from step to step). Measured at the
points below: E_KS second differences 471, 629, 354 Ha/Bohr^2 and O 1s
up to 588 with that fit; 0.88-0.89 and 0.02 with density fitting, which
the smooth fit matches.
"""
import numpy as np
from pyscf import gto

from tests.photophysics_cases import run_of

#: formaldehyde, Angstrom (C, O, H, H): the QUEST C2v structure
CH2O = ('C 0.0 0.0 -0.60298508; O 0.0 0.0 0.60539399; '
        'H 0.0 0.93467313 -1.18217476; H 0.0 -0.93467313 -1.18217476')
#: Bohr; the points h0 + k STEP, k = 0..4, along O z, where the -jkfit-on-ri
#: fit's feature sits
H0, STEP = -1.5e-3, 2.5e-4
#: Ha/Bohr^2: max - min of the three inner second differences of E_KS
#: (density fitting: 0.002; the feature: 275)
SPREAD_BAR_E = 0.05
#: Ha/Bohr^2: the largest |second difference| of the O 1s energy
#: (density fitting: 0.02; the feature: 629)
ABS_BAR_EPS = 1.0


def test_the_mean_field_is_smooth_along_the_co_stretch(tmp_path):
    run = run_of(tmp_path, '--basis', 'aug-cc-pvdz', '--scf-grid', 'G3')
    mol = gto.M(atom=CH2O, basis='aug-cc-pvdz', verbose=0)
    energy, core = [], []
    for k in range(5):
        coords = mol.atom_coords().copy()
        coords[1, 2] += H0 + k * STEP
        m = mol.copy()
        m.set_geom_(coords, unit='Bohr')
        m.build(False, False)
        mf = run.factory(m)
        energy.append(mf.e_tot)
        core.append(float(np.asarray(mf.mo_energy)[0]))

    def second(a):
        a = np.asarray(a)
        return (a[2:] + a[:-2] - 2 * a[1:-1]) / STEP ** 2
    d2e, d2c = second(energy), second(core)
    print(f'd2 E_KS {d2e}, d2 eps(O 1s) {d2c} (Ha/Bohr^2)')
    assert np.ptp(d2e) < SPREAD_BAR_E, (
        f'the ISDF-K energy is rough along the C=O stretch: second '
        f'differences {d2e} Ha/Bohr^2 at {STEP} Bohr')
    assert np.abs(d2c).max() < ABS_BAR_EPS, (
        f'the ISDF-K O 1s energy is rough along the C=O stretch: second '
        f'differences {d2c} Ha/Bohr^2 at {STEP} Bohr')
