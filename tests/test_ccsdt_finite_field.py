"""The Lambda-CCSDT equations and the CCSDT one-particle density, triples included, against finite differences.

For a one-electron operator V added to the MO-basis core Hamiltonian with the orbitals held fixed (no new SCF), the
CCSDT energy E(lam) is a function of lam alone, and the unrelaxed Lambda density D (the one `compute_ccsdt_density_matrix`
returns) must satisfy dE/dlam = Tr(D V) at lam = 0. Only the Lambda-based density obeys this: it is the derivative of the
CCSDT Lagrangian, so a wrong L3 equation, a wrong triples term of D, or a wrong T3 shows up as a difference that
does not shrink with lam. The other checks of this family reach the triples only in limits where they vanish (T3 = L3 = 0
against pyscf, H2).

Procedure (per molecule and operator): the amplitudes are solved to a residual of 1e-12 at lam = 0 and +-h, h = 0.02,
0.01, 0.005, the Lambda equations to 1e-11; the central difference at each h is compared with Tr(D V), and the
Richardson combination (4 C(h/2) - C(h)) / 3 of the two smaller steps removes the h^2 term.

Bars (measured on H2O/STO-3G with the oxygen-hydrogen geometry below, 2 threads): the central difference falls by 4.00
(3.9-4.1) per halving of h, and the Richardson difference of the two smaller steps is 1.4e-9 (dipole) and 4e-12
(random operator); on LiH/STO-3G with the random operator 6e-11. The bar is 1e-8, a factor 7 above the worst of
these (the residual error is the h^4 term of the dipole), and the ratio bar is 3.7 to 4.3. LiH is run with the random
operator only: its dipole is large enough that h = 0.02 is not in the h^2 regime.

The test has teeth: with L3 set to zero in D the difference is 5e-5 (dipole) and 8e-6 (random operator), hundreds to thousands
of times the bar; the second test asserts a factor of 500.
"""
import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerics.numerics import CCSDTIteration, CCSDTNumerics, Numerics
from src.SingleReference.CC.ccsdt import compute_ccsdt_density_matrix
from src.SingleReference.CC.ccsdt.ground import amplitudes
from src.SingleReference.CC.ccsdt.integrals import build_spinorbital_integrals_from_mf, energy_denominators
from src.SingleReference.CC.ccsdt.lambdas import solver

STEPS = (0.02, 0.01, 0.005)
T_TOL, L_TOL = 1e-12, 1e-11
BAR = 1e-8
TIGHT = Numerics(ccsdt=CCSDTNumerics(density_ref_tol=T_TOL, density_lambda_tol=L_TOL, density_max_cycle=300))
RATIO_RANGE = (3.7, 4.3)
TEETH = 500          # the zero-L3 difference must exceed BAR by this factor (measured 770 to 5000)

H2O = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'
LIH = 'Li 0 0 0; H 0 0 1.5957'


def _iteration(tol):
    return CCSDTIteration(tol=tol, max_cycle=300, diis_space=8, diis_start=2)


def _energy(ints, lam, v_spin):
    """CCSDT total electronic energy with lam*V added to the one-electron part, orbitals fixed (the Fock operator
    shifts by lam*V because the two-electron integrals do not move)."""
    fock = ints['fock'] + lam * v_spin
    nocc, nvir = ints['nocc'], ints['nvir']
    o, v = slice(None, nocc), slice(nocc, None)
    e_ai, e_abij, e_abcijk = energy_denominators(ints['fock'], nocc, nvir)
    t1 = np.zeros((nvir, nocc))
    t2 = np.zeros((nvir, nvir, nocc, nocc))
    t3 = np.zeros((nvir, nvir, nvir, nocc, nocc, nocc))
    out = {}
    t1, t2, t3 = amplitudes.kernel(t1, t2, t3, fock, ints['g'], o, v, e_ai, e_abij, e_abcijk, ints['hf_energy'],
                                   _iteration(T_TOL), out=out)
    assert out['converged']
    return amplitudes.cc_energy(t1, t2, fock, ints['g'], o, v)


def _zero_l3_trace(ints, v_spin):
    """Tr(D V) with the triples multipliers dropped from D."""
    fock, g = ints['fock'], ints['g']
    nocc, nvir = ints['nocc'], ints['nvir']
    o, v = slice(None, nocc), slice(nocc, None)
    dens = energy_denominators(fock, nocc, nvir)
    t = (np.zeros((nvir, nocc)), np.zeros((nvir, nvir, nocc, nocc)), np.zeros((nvir,) * 3 + (nocc,) * 3))
    t1, t2, t3 = amplitudes.kernel(*t, fock, g, o, v, *dens, ints['hf_energy'], _iteration(T_TOL))
    l1, l2, l3 = solver.solve_lambda_ccsdt(t1, t2, t3, fock, g, o, v, *dens, _iteration(L_TOL), verbose=False)
    full = np.sum(solver.ccsdt_one_rdm(t1, t2, t3, l1, l2, l3, o, v) * v_spin)
    no_l3 = np.sum(solver.ccsdt_one_rdm(t1, t2, t3, l1, l2, np.zeros_like(l3), o, v) * v_spin)
    return full, no_l3


def _random_operator(nmo, seed):
    x = np.random.default_rng(seed).standard_normal((nmo, nmo))
    x = 0.5 * (x + x.T)
    return 0.3 * x / np.linalg.norm(x)


@pytest.fixture(scope='module')
def systems():
    out = {}
    for name, atom in (('H2O', H2O), ('LiH', LIH)):
        mol = gto.M(atom=atom, basis='sto-3g', verbose=0)
        mf = scf.RHF(mol)
        mf.conv_tol = 1e-12
        mf.run()
        out[name] = (mol, mf, build_spinorbital_integrals_from_mf(mf))
    return out


def _operator(mol, mf, kind):
    if kind == 'dipole_z':
        return mf.mo_coeff.T @ mol.intor('int1e_r')[2] @ mf.mo_coeff
    return _random_operator(mf.mo_coeff.shape[1], seed=7)


_CACHE = {}


def _measure(systems, name, kind):
    """(Tr(D V) from the density API, central differences at STEPS, Richardson of the two smaller steps, V in
    spin orbitals); the energies are solved once per case for both tests."""
    if (name, kind) not in _CACHE:
        mol, mf, ints = systems[name]
        v_mo = _operator(mol, mf, kind)
        c, s = mf.mo_coeff, mf.get_ovlp()
        v_ao = s @ c @ v_mo @ c.T @ s
        dm_ao = compute_ccsdt_density_matrix(mf, numerics=TIGHT, verbose=False)
        v_spin = np.kron(v_mo, np.eye(2))
        central = [(_energy(ints, h, v_spin) - _energy(ints, -h, v_spin)) / (2 * h) for h in STEPS]
        _CACHE[name, kind] = (np.sum(dm_ao * v_ao), central, (4 * central[2] - central[1]) / 3, v_spin)
    return _CACHE[name, kind]


CASES = (('H2O', 'dipole_z'), ('H2O', 'random'), ('LiH', 'random'))


@pytest.mark.parametrize('name,kind', CASES)
def test_density_is_the_ccsdt_energy_derivative(systems, name, kind):
    analytic, central, richardson, _ = _measure(systems, name, kind)
    errors = [c - analytic for c in central]
    assert abs(richardson - analytic) < BAR, (name, kind, richardson - analytic, errors)
    # the central-difference error is the h^2 term: it falls 4x per halving
    for coarse, fine in zip(errors[:-1], errors[1:]):
        assert RATIO_RANGE[0] < coarse / fine < RATIO_RANGE[1], (name, kind, errors)


@pytest.mark.parametrize('kind', ['dipole_z', 'random'])
def test_finite_field_has_teeth_without_l3(systems, kind):
    """D with L3 dropped misses the finite-difference derivative by far more than the bar."""
    _, ints = systems['H2O'][0], systems['H2O'][2]
    _, _, reference, v_spin = _measure(systems, 'H2O', kind)
    full, no_l3 = _zero_l3_trace(ints, v_spin)
    assert abs(reference - full) < BAR
    assert abs(reference - no_l3) > TEETH * BAR, abs(reference - no_l3)
