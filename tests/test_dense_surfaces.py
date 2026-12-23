"""The N+/-1 surface must be the derivative of its own energy.

`QuasiparticleSurface` exists so `optimize` can relax a cation or an anion on
E_0 -/+ eps^QP, which is what turns the 2024 paper's quasiparticle GRADIENTS
into its adiabatic ionization potentials. A surface is only usable for that if
its analytic gradient is the derivative of the energy the same object reports:
an optimizer walks on the gradient and reports the energy, so a mismatch
between them puts the minimum somewhere neither describes, and does it quietly.

This is deliberately checked against ITSELF rather than against the paper.
Agreement with Toelle sits at about 1 mHa/A across Tables I to III for reasons
not yet understood, and folding that in here would mean a genuine coding error
of the same size could never be told from the pre-existing residual.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import dft, gto, lib, scf

from tests.pins import assert_same
from src.Base.numerics.constants import (HARTREE_TO_EV, HARTREE_TO_MEV,
                                         SCF_DIFFERENTIABLE_GRAD_TOL,
                                         SCF_TIGHT_CONV_TOL)
from src.Base.numerics.numerics import Numerics
from src.Base.declaration import GroundState
from src.environments.environment import PointCharges
from src.Base.environment_seam import attach_environment
from src.environments.solvent_screening import (SolventScreening,
                                                attach_solvent_screening)
from src.Base.numerics.constants import (SCF_DIFFERENTIABLE_CONV_TOL,
                               SCF_DIFFERENTIABLE_GRAD_TOL,
                               SCF_ENERGY_CONV_TOL,
                               SCF_ENERGY_GRAD_TOL,
                               XC_SHIFT_GRADIENT_TOL)
from src.Base.factorization.isdf_jk import canonical_span_size, span_confined
from src.gradients.gwbse import dense_surfaces
from src.gradients.gwbse.dense_surfaces import (DenseBSESurface, DenseRPASurface,
                                                QuasiparticleSurface,
                                                kohn_sham_gradient_correction,
                                                mo_eri)
from src.gradients.gwbse.quasi_boson_adjoint import (BSEqbAdjoint as BSEqb,
                                                     QPqbAdjoint as QPqb)
from src.gradients.mean_field_surface import MeanFieldSurface
from src.gradients.surface import (FiniteDifferenceGradient,
                                   PotentialEnergySurface)
from tests.molecules import WATER

#: A two-point central difference has an O(h^2) truncation error, so comparing
#: at ONE step size cannot tell a correct gradient from one that is wrong by
#: less than that error. Measured here on H2/cc-pVDZ the difference falls by
#: exactly 4.00 per halving from 1e-4 at h = 0.02 to 3.9e-7 at h = 0.00125 --
#: no noise floor in sight -- so the two finest steps below are
#: Richardson-extrapolated and the residual gated at the round-off level
#: instead. The coarsest step only measures the order.
FD_STEPS = (1e-2, 5e-3, 2.5e-3)
FD_TOL = 1e-8
#: The extrapolation is only right where the error is c h^2: the change of the
#: difference over one halving, G(2h) - G(h) = 3 c h^2, must be four times the
#: next one, G(h) - G(h/2) = 3 c h^2 / 4. An error linear in h (a kink, a root
#: switching branch inside the stencil) gives two, round-off noise anything.
#: A term missing from the analytic gradient is an offset these differences
#: cancel; FD_TOL against the extrapolated value is what catches it.
FD_ORDER_TOL = 0.15


def order_ratio(coarsest, coarse, fine):
    """max |G(2h) - G(h)| / max |G(h) - G(h/2)| over three halving steps: 4
    when the finite-difference error is c h^2, 2 when it is linear in h.

    It is measured on three steps, not read off an extrapolation of two: the
    residuals of (4 G(h/2) - G(h)) / 3 are 4 (G(h) - G(h/2)) / 3 and
    (G(h) - G(h/2)) / 3, whose ratio is 4 whatever the data."""
    return (np.max(np.abs(coarsest - coarse))
            / max(np.max(np.abs(coarse - fine)), 1e-300))


def richardson(surface, steps=FD_STEPS):
    """(gradient extrapolated to h -> 0, the order ratio of `order_ratio`).

    G(h) = G + c h^2, so (4 G(h/2) - G(h)) / 3 on the two finest steps cancels
    the leading error; the third, coarser step says whether the error really
    was O(h^2) there.
    """
    coarsest, coarse, fine = (
        FiniteDifferenceGradient(surface, h=h).total_gradient()[0]
        for h in steps)
    extrapolated = (4.0 * fine - coarse) / 3.0
    return extrapolated, order_ratio(coarsest, coarse, fine)


def test_the_order_ratio_tells_h_squared_from_h():
    """The order gate can fail: a synthetic gradient whose error is c h^2
    passes it, one whose error is linear in h does not, and a constant offset
    on top (a missing analytic term) leaves the ratio alone."""
    exact, c = np.array([0.3, -0.1]), np.array([2.0, -5.0])
    h = np.array(FD_STEPS)
    quadratic = [exact + c * x ** 2 for x in h]
    linear = [exact + c * x for x in h]
    offset = [g + 1e-3 for g in quadratic]
    assert abs(order_ratio(*quadratic) - 4.0) < 1e-9
    assert abs(order_ratio(*linear) - 2.0) < 1e-9
    assert abs(order_ratio(*linear) - 4.0) > FD_ORDER_TOL * 4.0
    assert abs(order_ratio(*offset) - 4.0) < 1e-9


def rhf(mol):
    """Tight enough to differentiate: the Lagrangian assumes the occupied-
    virtual Fock block vanishes, so a loose SCF biases the force rather than
    degrading it gracefully."""
    mf = scf.RHF(mol)
    mf.conv_tol = SCF_TIGHT_CONV_TOL
    mf.conv_tol_grad = SCF_DIFFERENTIABLE_GRAD_TOL
    mf.max_cycle = 200
    mf.kernel()
    return mf


def pbe0(mol):
    """A global hybrid: the exact-exchange fraction is what makes the
    Kohn-Sham repair and its gradient nonzero, and a pure functional would
    leave `exx_double_counting`'s two halves coinciding with the wrong ones."""
    mf = dft.RKS(mol, xc='pbe0')
    mf.grids.level = 5
    mf.conv_tol = 1e-14
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = 200
    mf.kernel()
    return mf


def h2():
    return gto.M(atom='H 0 0 0; H 0 0 0.7413', basis='cc-pvdz', verbose=0)


def water():
    """Three atoms, so the gradient has directions the diatomics cannot test:
    a bond length alone never exercises the off-axis components."""
    return gto.M(atom=WATER,
                 basis='sto-3g', verbose=0)


@pytest.mark.parametrize('charge_change', (-1, +1))
@pytest.mark.parametrize('screening', ('rpa', 'tda'))
def test_the_gradient_is_the_derivative_of_the_energy(charge_change, screening):
    surface = QuasiparticleSurface(h2(), rhf, charge_change=charge_change,
                                   screening=screening, numerics=Numerics())
    g_analytic, e, _ = surface.total_gradient()
    g_fd, ratio = richardson(surface)
    assert abs(ratio - 4.0) < FD_ORDER_TOL * 4.0, (
        f'{surface.label()}: the finite-difference error fell by {ratio:.2f} '
        f'per halving, not 4 -- so it is not O(h^2) truncation, and a term '
        f'that survives h -> 0 is a term that is missing')
    assert np.max(np.abs(g_analytic - g_fd)) < FD_TOL, (
        f'{surface.label()}: analytic {g_analytic[1, 2]:.10f} vs h -> 0 '
        f'{g_fd[1, 2]:.10f}')


def test_a_hartree_fock_reference_is_not_read_as_a_kohn_sham_one():
    """<p|Sigma_x - v_xc|p> is zero on Hartree-Fock analytically and round-off
    numerically, so the guard refusing to differentiate that shift has to ask
    its MAGNITUDE: asked as `delta.any()` it refuses the one reference this
    route can differentiate, and the excited-state gradient is then unreachable
    on every molecule.

    H2/sto-3g cannot see this. At two basis functions the shift cancels to
    exactly 0.0 and the guard stays quiet whichever way it is written, which is
    how a defect passes a suite that exercises this path. Water is the
    smallest case here whose round-off is real.
    """
    mol = water()
    surface = DenseBSESurface(mol, scf=rhf, numerics=Numerics())
    shift = np.max(np.abs(np.asarray(surface.xc_shift(rhf(mol)))))
    assert 0.0 < shift < XC_SHIFT_GRADIENT_TOL, (
        f'this molecule does not exercise the defect: the Hartree-Fock '
        f'shift is {shift:.3e} Ha, which is not round-off below the '
        f'{XC_SHIFT_GRADIENT_TOL:.0e} Ha threshold the guard asks against')
    g, e, info = surface.total_gradient(mol)
    assert np.all(np.isfinite(g)) and info['omega'] > 0.0


def test_a_shift_large_enough_to_carry_a_force_is_still_refused():
    """The other half: what the guard exists for must keep being refused. A
    tenth of a Hartree per orbital is a Kohn-Sham shift, and its nuclear
    derivative is not assembled on this route."""
    mol = water()
    mf = rhf(mol)
    b = BSEqb(mf, mo_eri(mf, mol), mol.nelectron // 2,
              delta=np.full(mol.nao, 0.1))
    with pytest.raises(NotImplementedError, match='Sigma_x - v_xc'):
        b.partials(0)


def test_the_excited_state_gradient_is_the_derivative_of_its_own_energy():
    """The excited surface an optimizer walks on, gated the way the
    quasiparticle surfaces above are: an optimizer reports the energy and steps
    on the gradient, so a mismatch puts the minimum where neither describes."""
    surface = DenseBSESurface(water(), scf=rhf, numerics=Numerics())
    g_analytic, _, _ = surface.total_gradient()
    g_fd, ratio = richardson(surface)
    assert abs(ratio - 4.0) < FD_ORDER_TOL * 4.0, (
        f'the finite-difference error fell by {ratio:.2f} per halving, not 4')
    assert np.max(np.abs(g_analytic - g_fd)) < FD_TOL, (
        f'analytic vs h -> 0: {np.max(np.abs(g_analytic - g_fd)):.3e}')


def test_the_gradient_survives_more_than_one_bond_direction():
    """A diatomic tests one component of one atom. Water tests nine."""
    surface = QuasiparticleSurface(water(), rhf, charge_change=-1, numerics=Numerics())
    g_analytic, _, _ = surface.total_gradient()
    g_fd, ratio = richardson(surface)
    assert abs(ratio - 4.0) < FD_ORDER_TOL * 4.0, ratio
    assert np.max(np.abs(g_analytic - g_fd)) < FD_TOL, (
        np.max(np.abs(g_analytic - g_fd)))


def test_the_gradient_sums_to_zero_over_atoms():
    """A translation cannot change the energy, so this is the cheapest honest
    check that no skeleton derivative is missing -- and unlike the finite
    difference it cannot be fooled by an error the energy shares."""
    for charge_change in (-1, +1):
        surface = QuasiparticleSurface(water(), rhf,
                                       charge_change=charge_change, numerics=Numerics())
        g, _, _ = surface.total_gradient()
        assert np.max(np.abs(g.sum(axis=0))) < 1e-8, g.sum(axis=0)


def test_it_is_a_potential_energy_surface():
    """`optimize` takes anything with this shape, so the shape is the contract."""
    surface = QuasiparticleSurface(h2(), rhf, numerics=Numerics())
    assert isinstance(surface, PotentialEnergySurface)
    assert 'G0W0' in surface.label()


def test_the_orbital_is_held_across_a_displacement():
    """The frozen convention: re-choosing the quasiparticle HOMO mid-walk would
    change WHICH ionization the surface describes, which is a discontinuity in
    the energy rather than a better answer."""
    surface = QuasiparticleSurface(h2(), rhf, charge_change=-1, numerics=Numerics())
    chosen = surface.orbital
    stretched = gto.M(atom='H 0 0 0; H 0 0 0.9', basis='cc-pvdz', verbose=0)
    surface.total_energy(stretched)
    assert surface.orbital == chosen
    assert surface.refreeze(stretched).mol0 is stretched


def test_an_impossible_process_is_refused():
    for bad in (0, +2, -3):
        with pytest.raises(ValueError, match='charge_change'):
            QuasiparticleSurface(h2(), rhf, charge_change=bad, numerics=Numerics())
    with pytest.raises(ValueError, match='screening'):
        QuasiparticleSurface(h2(), rhf, screening='gw', numerics=Numerics())


def test_the_ground_state_surface_is_also_its_own_derivative():
    surface = DenseRPASurface(water(), rhf, numerics=Numerics())
    g_analytic, _, _ = surface.total_gradient()
    g_fd, ratio = richardson(surface)
    assert abs(ratio - 4.0) < FD_ORDER_TOL * 4.0, ratio
    assert np.max(np.abs(g_analytic - g_fd)) < FD_TOL
    assert isinstance(surface, PotentialEnergySurface)


@pytest.mark.parametrize('screening,neutral', (('rpa', DenseRPASurface),
                                               ('tda', MeanFieldSurface)))
def test_the_two_legs_of_an_ionization_share_one_ground_state(screening, neutral):
    """AT ONE GEOMETRY the difference of the two surfaces must be exactly the
    quasiparticle energy and nothing else.

    An adiabatic IP is a difference of two minima, so whatever E_0 sits inside
    E^{N-1} has to be the neutral surface too. The Tamm-Dancoff quasiparticle
    surface carries no correlation energy -- the convention Tables II and III
    are computed in -- so its partner is the bare mean field, and pairing it
    with E_HF + E_c instead leaves -E_c in the difference. That is +11 eV on
    benzene and it arrives wearing the units of an ionization potential, which
    is why this is checked rather than assumed: every gradient test here
    examines ONE surface, and this defect exists only between two.
    """
    mol = h2()
    cation = QuasiparticleSurface(mol, rhf, charge_change=-1,
                                  screening=screening, numerics=Numerics())
    vertical = cation.total_energy(mol) - neutral(mol, rhf, numerics=Numerics()).total_energy(mol)
    _, _, diag = cation.total_gradient(mol)
    assert abs(vertical + diag['qp_energy_eV'] / HARTREE_TO_EV) < 1e-10, (
        f'{screening}: E^(N-1) - E^N is {vertical:.10f} Ha but the '
        f'quasiparticle energy is {diag["qp_energy_eV"] / HARTREE_TO_EV:.10f} '
        f'-- the two legs are not on the same ground state')


def test_the_excitation_is_reachable_on_a_kohn_sham_reference():
    """The letter's second starting point is BHLYP and its transition energies
    on it are single points, so an ENERGY must be reachable there: E_0 is
    repaired to the plasmon formula's E_HF + E_c^dRPA rather than left as
    E_KS + E_c^dRPA, which would count the correlation in E_xc twice. The
    (F, ERI, t) partials alone still refuse the shift; the surface assembles
    its derivative (`test_a_kohn_sham_excited_state_is_its_own_derivative`).
    """
    def bhlyp(m):
        mf = dft.RKS(m)
        mf.xc = 'bhandhlyp'
        mf.conv_tol = 1e-12
        mf.kernel()
        return mf

    mol = water()
    surface = DenseBSESurface(mol, scf=bhlyp, numerics=Numerics())
    mf = surface.scf_factory(mol)
    shift = np.max(np.abs(np.asarray(surface.xc_shift(mf))))
    assert shift > XC_SHIFT_GRADIENT_TOL, (
        f'a Kohn-Sham reference must carry a real shift, not {shift:.3e} Ha')

    b, _, _, _, e0 = surface._solve(mol, mf)
    assert np.isfinite(e0) and b.Omega[0] > 0.0

    # What the repair is worth, asked as a starting-point SPREAD, since E_0 is
    # meant to be one functional of the density and not of the mean field that
    # produced it. Corrected, the two references land 11 mHa apart here, which
    # is the genuine difference between two densities; uncorrected they are
    # 338 mHa apart, and that gap is E_xc - E_x^exact rather than anything
    # physical.
    e0_hf = DenseBSESurface(mol, scf=rhf, numerics=Numerics())._solve(mol, rhf(mol))[4]
    uncorrected = mf.e_tot + b.qp.qb.e_corr()
    assert abs(e0 - e0_hf) < 0.05, (
        f'E_0 moved {abs(e0 - e0_hf) * 1e3:.1f} mHa with the starting point')
    assert abs(uncorrected - e0_hf) > 0.3, (
        'this molecule does not show the double counting the correction '
        'removes, so the test does not test it')
    with pytest.raises(NotImplementedError, match='Sigma_x - v_xc'):
        b.partials(0)


def test_repairing_e0_leaves_a_hartree_fock_reference_bit_identical():
    """The correction is what allows a Kohn-Sham reference through, and every
    cubic gate is a difference measured from this route's Hartree-Fock
    numbers. It is identically zero there, and `assert ==` rather than a
    tolerance is the point: a reference that moved by even a rounding would
    move all of those at once."""
    from src.SingleReference.LinearResponse.rpa_energy import (
        exx_double_counting)

    mol = water()
    assert exx_double_counting(rhf(mol), mol) == 0.0


def test_the_energy_threshold_does_not_move_an_excitation_energy():
    """A mean field that will only be READ from does not need the convergence
    a mean field that will be DIFFERENTIATED needs, and on a Kohn-Sham
    reference the difference is most of the cost: the differentiable pair sits
    at or below the exchange-correlation grid's own noise floor, so the SCF
    spends its cycles chasing that noise.

    What must not change is the answer. Measured on acrolein/def2-SVP the two
    thresholds agree to 0.0012 meV over 915 roots while the loose one runs
    three times faster; this gates the same statement on a molecule small
    enough for a suite.
    """
    def ks(conv_tol, conv_tol_grad):
        def build(m):
            mf = dft.RKS(m)
            mf.xc = 'bhandhlyp'
            mf.grids.level = 5
            mf.conv_tol = conv_tol
            mf.conv_tol_grad = conv_tol_grad
            mf.max_cycle = 200
            mf.kernel()
            return mf
        return build

    mol = water()
    tight = DenseBSESurface(mol, scf=ks(SCF_DIFFERENTIABLE_CONV_TOL,
                                        SCF_DIFFERENTIABLE_GRAD_TOL), numerics=Numerics())
    loose = DenseBSESurface(mol, scf=ks(SCF_ENERGY_CONV_TOL,
                                        SCF_ENERGY_GRAD_TOL), numerics=Numerics())
    a = tight._solve(mol, tight.scf_factory(mol))[0].Omega
    b = loose._solve(mol, loose.scf_factory(mol))[0].Omega
    worst = np.max(np.abs(np.asarray(a) - np.asarray(b))) * HARTREE_TO_MEV
    assert worst < 0.05, (
        f'the energy threshold moved an excitation energy by {worst:.4f} meV; '
        f'it is meant to be invisible to everything but the wall clock')


@pytest.mark.parametrize('build', (
    lambda mol: DenseRPASurface(mol, pbe0, numerics=Numerics()),
    lambda mol: QuasiparticleSurface(mol, pbe0, charge_change=-1, numerics=Numerics())))
def test_a_kohn_sham_reference_is_differentiated_and_not_refused(build):
    """The two ground-state surfaces on a Kohn-Sham starting point, gated the
    way their Hartree-Fock selves are: the force must be the derivative of the
    energy the same object reports.

    THREE TERMS MAKE IT ONE. E_0 is E_HF[rho], so the exact-exchange double
    counting rides along with its own orbital response and skeleton; the
    quasiparticle energy carries <p|Sigma_x - v_xc|p>, whose derivative enters
    weighted by the root's quasiparticle weight; and the Fock partial is folded
    on the REFERENCE'S Fock rather than the Hartree-Fock one
    (`kohn_sham_correlation_gradients`). With each removed in turn the
    residual here went from 5.4e-11 to 1.0e-02, 3.4e-10 to 5.0e-02 and 3.4e-10
    to 3.4e-02 respectively, and doubling the correction instead of dropping it
    is equally visible.

    H2 is enough to see all three -- the defects above are eight orders over the
    gate -- and it is what keeps this test at seconds. Water/sto-3g agrees to
    2.4e-09 on the ground state and 1.3e-07 on the quasiparticle surface, where
    the exchange-correlation QUADRATURE is the floor and not the assembly: the
    shift term weights one orbital's density, which the grid resolves worse than
    the total, and refining it moves that pair to 7.7e-10 and 1.3e-08 while the
    analytic force's own translational invariance tracks them (8.9e-10 and
    1.9e-09).
    """
    surface = build(h2())
    g_analytic, _, _ = surface.total_gradient()
    g_fd, ratio = richardson(surface)
    assert abs(ratio - 4.0) < FD_ORDER_TOL * 4.0, (
        f'{surface.label()}: the finite-difference error fell by {ratio:.2f} '
        f'per halving, not 4 -- a term that survives h -> 0 is one that is '
        f'missing')
    assert np.max(np.abs(g_analytic - g_fd)) < FD_TOL, (
        f'{surface.label()}: analytic vs h -> 0 '
        f'{np.max(np.abs(g_analytic - g_fd)):.3e}')


def lrc_wpbeh(mol):
    """The range-separated hybrid the production runs relax on: a long-range
    exchange channel the shift's derivative must carry beside the global
    fraction."""
    mf = dft.RKS(mol, xc='lrc-wpbeh')
    mf.grids.level = 5
    mf.conv_tol = 1e-14
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = 200
    mf.kernel()
    return mf


@pytest.mark.parametrize('spin', ('singlet', 'triplet'))
@pytest.mark.parametrize('factory', (pbe0, lrc_wpbeh))
def test_a_kohn_sham_excited_state_is_its_own_derivative(factory, spin):
    """BSE@G0W0 on a Kohn-Sham reference, the force against the surface's
    own energy.

    Every solved orbital carries <p|Sigma_x - v_xc|p>, and Omega reads it
    through the BSE diagonal at the root's quasiparticle weight: dropping that
    term moves the force by 2.2-3.1e-2 Ha/Bohr here. E_0 = E_HF[rho] adds the
    exact-exchange double counting; both come off
    `kohn_sham_gradient_correction`.
    """
    surface = DenseBSESurface(h2(), scf=factory, spin=spin, numerics=Numerics())
    g_analytic, _, _ = surface.total_gradient()
    g_fd, ratio = richardson(surface)
    assert abs(ratio - 4.0) < FD_ORDER_TOL * 4.0, (
        f'{factory.__name__} {spin}: the finite-difference error fell by '
        f'{ratio:.2f} per halving, not 4')
    assert np.max(np.abs(g_analytic - g_fd)) < FD_TOL, (
        f'{factory.__name__} {spin}: analytic vs h -> 0 '
        f'{np.max(np.abs(g_analytic - g_fd)):.3e}')
    assert np.max(np.abs(g_analytic.sum(axis=0))) < FD_TOL


def test_the_kohn_sham_correction_is_zero_on_hartree_fock_and_not_on_a_hybrid():
    """`assert ==` rather than a tolerance, and that is the point: every cubic
    gate is a difference measured from this route's Hartree-Fock numbers, so a
    correction that was merely small there would move all of them at once. On a
    hybrid the same two terms must be real, or the gate above would be passing
    on arithmetic that does nothing."""
    mol = water()
    nocc = mol.nelectron // 2
    weights = np.zeros(mol.nao)
    weights[nocc - 1] = 1.0

    y, g = kohn_sham_gradient_correction(mol, rhf(mol), nocc)
    assert np.array_equal(y, np.zeros_like(y)), 'orbital response'
    assert np.array_equal(g, np.zeros_like(g)), 'skeleton'

    # The quasiparticle half cancels NUMERICALLY rather than exactly -- it is a
    # difference of two Coulomb/exchange builds, and Sigma_x - v_xc is the zero
    # operator on Hartree-Fock only analytically. That is why no shift is
    # applied there in the first place: 1e-31 is not zero, and this route's
    # Hartree-Fock numbers are gated bitwise.
    y_qp, g_qp = kohn_sham_gradient_correction(mol, rhf(mol), nocc, weights)
    assert np.abs(y_qp).max() < 1e-12 and np.abs(g_qp).max() < 1e-12

    y, g = kohn_sham_gradient_correction(mol, pbe0(mol), nocc)
    assert np.abs(y).max() > 1e-3 and np.abs(g).max() > 1e-3
    y_qp, g_qp = kohn_sham_gradient_correction(mol, pbe0(mol), nocc, weights)
    assert np.abs(y_qp - y).max() > 1e-3, 'the quasiparticle shift is not in it'
    assert np.abs(g_qp - g).max() > 1e-3


def test_the_declaration_follows_the_reference_the_factory_builds():
    """E_0 is one functional of the density, but WHICH mean field produced that
    density is part of the declaration: two surfaces may only be differenced if
    they share it, and a surface that called its PBE0 reference Hartree-Fock
    would let that difference be taken silently."""
    mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
    assert DenseRPASurface(mol, rhf, numerics=Numerics()).physics_ground_state == GroundState('rpa',
                                                                         'hf')
    assert DenseRPASurface(mol, pbe0, numerics=Numerics()).physics_ground_state == GroundState(
        'rpa', 'pbe0')
    assert QuasiparticleSurface(mol, pbe0, numerics=Numerics()).physics_ground_state == GroundState(
        'rpa', 'pbe0')


def test_the_quasiparticle_shift_reaches_a_kohn_sham_surface():
    """G0W0 takes out the static exchange-correlation potential the reference
    already counted, and a surface that dropped it would report an ionization
    potential eV out with a gradient that still passed every check above -- a
    force is the derivative of whatever its surface reports, right or wrong.

    Hartree-Fock is the other half: there v_xc IS Sigma_x, the shift is
    round-off, and it is not applied at all, which is what keeps this route's
    Hartree-Fock numbers the oracle they are gated as."""
    mol = h2()
    for factory, moves in ((pbe0, True), (rhf, False)):
        surface = QuasiparticleSurface(mol, factory, charge_change=-1, numerics=Numerics())
        mf = surface.scf_factory(mol)
        _, _, info = surface.total_gradient(mol, mf)
        bare = QPqb(mf.mo_energy, mo_eri(mf, mol), mol.nelectron // 2,
                    screening='rpa')
        # the seeded Newton lands one ulp from the unseeded root, so the
        # Hartree-Fock statement is a tolerance and not an equality
        shift = abs(info['qp_energy_eV']
                    - bare.solve_diag(surface.orbital)[0] * HARTREE_TO_EV)
        assert (shift > 1.0) if moves else (shift < 1e-9), shift


def solvated_pair(mol):
    """(PCM-relaxed mean field, mean field with an `Environment` attached).

    The two markers of a continuum, and NEITHER IMPLIES THE OTHER: pyscf's PCM
    relaxes the orbitals inside the reaction field and leaves `with_solvent`,
    while an `Environment` is attached after the SCF as `with_screening` and
    dresses the interaction the post-SCF methods see. A guard that watched only
    one would let the other through.
    """
    return (SolventScreening(mol, solvent='water').mean_field(mol, rhf, Numerics()),
            attach_solvent_screening(rhf(mol), solvent='water', mol=mol))


def test_a_solvated_mean_field_is_refused_wherever_e_c_is_reported():
    """The dense (pq|rs) is the BARE interaction and consults no environment,
    so E_c^dRPA off it is a different functional from the one the cubic chain
    builds on the SAME mean field -- 5.3 mHa apart for water in water, against
    the 1e-4 Ha a relaxed geometry needs. Computing it silently is wrong;
    the guard refuses.

    The guard is asserted through the mean field passed to the energy, not
    through the stored factory, because that is the path a dense-versus-cubic
    comparison takes: one SCF handed to both routes.
    """
    mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
    for solvated in solvated_pair(mol):
        reporters = (
            lambda: DenseRPASurface(mol, rhf, numerics=Numerics()).total_energy(mol, solvated),
            lambda: DenseRPASurface(mol, rhf, numerics=Numerics()).total_gradient(mol, solvated),
            lambda: QuasiparticleSurface(mol, rhf, numerics=Numerics()).total_energy(mol, solvated),
            lambda: DenseBSESurface(mol, scf=rhf, numerics=Numerics()).total_energy(mol, solvated),
            lambda: DenseBSESurface(mol, scf=rhf,
                                    numerics=Numerics()).total_gradient(mol, solvated),
        )
        for report in reporters:
            with pytest.raises(ValueError, match='continuum'):
                report()


def test_the_refusal_spares_everything_that_carries_no_correlation_energy():
    """A guard that refused more widely would be a worse defect than the one it
    fixes, so what it must NOT touch is asserted too.

    The gas phase is the overwhelmingly common path; fixed point charges do not
    respond and so leave the interaction bare, which is exactly what this route
    computes; the Tamm-Dancoff surface is E_HF -/+ eps^QP and has no E_c in it;
    and an excitation energy is a difference that never sees E_0.
    """
    mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
    gas = DenseRPASurface(mol, rhf, numerics=Numerics()).total_energy(mol)
    # each surface runs its own SCF: the same energy to a few ulp, not bitwise
    assert_same(DenseRPASurface(mol, rhf, numerics=Numerics()).total_energy(mol, rhf(mol)),
                gas, quantity='energy', label='gas, mean field handed')
    assert np.isfinite(DenseRPASurface(mol, rhf, numerics=Numerics()).total_gradient(mol)[1])

    charges = attach_environment(rhf(mol), PointCharges([[0.0, 0.0, 5.0]],
                                                        [0.4]))
    # a fixed charge screens nothing, so the bare (pq|rs) is right for it
    assert_same(DenseRPASurface(mol, rhf, numerics=Numerics()).total_energy(mol, charges),
                gas, quantity='energy', label='fixed point charges')

    pcm, _ = solvated_pair(mol)
    tda = QuasiparticleSurface(mol, rhf, screening='tda', numerics=Numerics())
    assert np.isfinite(tda.total_energy(mol, pcm))
    assert np.isfinite(DenseBSESurface(mol, scf=rhf, numerics=Numerics()).excitation(mol,
                                                                       pcm))


def test_a_solvated_mean_field_is_refused_wherever_a_force_is_reported():
    """The dense Lagrangian has no reaction-field response, so no dense force
    on a mean field carrying a continuum is the derivative of anything.

    The orbital multipliers solve against the gas-phase Fock response and the
    skeleton reads the bare one-electron Hamiltonian, so a PCM-relaxed mean
    field loses the cavity's answer to the moving density and nuclei, and an
    attached environment is ignored altogether. That holds for every
    screening: the Tamm-Dancoff surfaces carry no E_c^dRPA, which is why their
    ENERGIES pass the guard above, but their forces are as blind as the rest.
    """
    mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
    for solvated in solvated_pair(mol):
        reporters = (
            lambda: DenseBSESurface(mol, scf=rhf, numerics=Numerics()).excitation_gradient(
                mol, solvated),
            lambda: DenseBSESurface(mol, variant='BSE@GWtda',
                                    scf=rhf, numerics=Numerics()).total_gradient(mol, solvated),
            lambda: QuasiparticleSurface(mol, rhf, screening='tda', numerics=Numerics()
                                         ).total_gradient(mol, solvated),
            lambda: QuasiparticleSurface(mol, rhf, numerics=Numerics()).total_gradient(mol,
                                                                  solvated),
        )
        for report in reporters:
            with pytest.raises(ValueError, match='reaction-field response'):
                report()


def test_the_excitation_energy_is_the_one_the_gradient_reports():
    """`excitation` reads Omega without a force, and it is the same
    Omega `excitation_gradient` returns, bit for bit on the BLAS the pin files
    record (two evaluations, each its own SCF; energy class bar elsewhere)."""
    mol = h2()
    surface = DenseBSESurface(mol, scf=rhf, numerics=Numerics())
    assert_same(surface.excitation(mol),
                surface.excitation_gradient(mol)[1])


def test_a_triplet_surface_is_its_own_derivative_and_is_not_the_singlet():
    """The dense route solves the triplet BSE, and its gradient is complete.

    Kappa weights the bare exchange (ia|jb) in A and in B, and nothing else:
    the screened term W, the quasiparticle energies and every quasi-boson
    normalization are spin-independent. The gradient therefore needs no
    separate treatment -- the one place kappa appears in `partials` is the
    derivative of those two terms.

    Two assertions, because either alone passes on a broken kernel. The
    Richardson gate says the gradient is the derivative of THIS kernel, which a
    kappa applied consistently but wrongly would also satisfy; the separation
    from the singlet says kappa is actually being applied, which a gradient
    check cannot see.
    """
    triplet = DenseBSESurface(water(), scf=rhf, spin='triplet', numerics=Numerics())
    g_analytic, _, _ = triplet.total_gradient()
    g_fd, ratio = richardson(triplet)
    assert abs(ratio - 4.0) < FD_ORDER_TOL * 4.0, (
        f'the finite-difference error fell by {ratio:.2f} per halving, not 4')
    assert np.max(np.abs(g_analytic - g_fd)) < FD_TOL, (
        f'analytic vs h -> 0: {np.max(np.abs(g_analytic - g_fd)):.3e}')

    om_t = DenseBSESurface(water(), scf=rhf,
                           spin='triplet', numerics=Numerics()).excitation_gradient()[1]
    om_s = DenseBSESurface(water(), scf=rhf,
                           spin='singlet', numerics=Numerics()).excitation_gradient()[1]
    # Dropping a positive-definite bare-exchange coupling can only lower the
    # root, so the ORDERING is physics and not a tolerance.
    assert om_t < om_s, f'triplet {om_t} is not below singlet {om_s}'
    assert om_s - om_t > 1e-3, (
        f'singlet and triplet differ by {om_s - om_t:.2e} Ha, which is what a '
        f'kappa that never reached the kernel would give')


def test_an_unknown_multiplicity_is_refused():
    """KAPPA has two entries; anything else is a typo, not a third spin state."""
    with pytest.raises(ValueError, match='spin'):
        DenseBSESurface(water(), scf=rhf, spin='quintet', numerics=Numerics())


def df_rhf(auxbasis):
    """`rhf` density-fitted in `auxbasis`."""
    def factory(mol):
        mf = scf.RHF(mol).density_fit(auxbasis=auxbasis)
        mf.conv_tol = SCF_TIGHT_CONV_TOL
        mf.conv_tol_grad = SCF_DIFFERENTIABLE_GRAD_TOL
        mf.max_cycle = 200
        mf.kernel()
        return mf
    return factory


#: (mean field, the surface's auxbasis) whose two-electron integrals differ:
#: a force on them is off its own energy (water/cc-pVDZ, along one random
#: direction: 3.7e-6 and 5.2e-5 Ha/Bohr; matched pairs 2e-9, the step's
#: truncation)
MISMATCHED = {'df/exact': (df_rhf('cc-pvdz-jkfit'), None),
              'exact/ri': (rhf, 'cc-pvdz-ri'),
              'df/other-ri': (df_rhf('cc-pvdz-jkfit'), 'cc-pvdz-ri')}


@pytest.mark.parametrize('case', list(MISMATCHED))
def test_a_force_on_mismatched_integrals_is_refused(case):
    """The gradient engine builds the mean field's orbital response from the
    post-SCF integrals; a mean field converged on other integrals gives a
    force that is no energy's derivative, so both forces refuse it. The
    energy, a well-defined functional, is still reported."""
    factory, aux = MISMATCHED[case]
    mol = water()
    surface = DenseBSESurface(mol, scf=factory, auxbasis=aux, numerics=Numerics())
    for force in (surface.total_gradient, surface.excitation_gradient):
        with pytest.raises(ValueError, match='not be the derivative'):
            force(mol)
    assert np.isfinite(surface.total_energy(mol))


def test_matched_integrals_keep_their_force(monkeypatch):
    """A density-fitted mean field under the same auxiliary basis is a
    derivative of its energy (one central difference along a fixed
    direction), and an exact pair's force is bit for bit the one without
    the guard."""
    mol = water()
    surface = DenseBSESurface(mol, scf=df_rhf('cc-pvdz-ri'),
                              auxbasis='cc-pvdz-ri', numerics=Numerics())
    g, _, _ = surface.total_gradient(mol)
    rng = np.random.default_rng(3)
    d = rng.standard_normal((mol.natm, 3))
    d /= np.linalg.norm(d)
    h, x0 = 2e-4, mol.atom_coords()

    def energy(sign):
        return surface.total_energy(mol.set_geom_(x0 + sign * h * d,
                                                  unit='Bohr', inplace=False))

    fd = (energy(+1) - energy(-1)) / (2 * h)
    assert abs(float(np.sum(g * d)) - fd) < 1e-7

    exact = DenseBSESurface(mol, scf=rhf, numerics=Numerics())
    guarded = exact.total_gradient(mol)[0]
    monkeypatch.setattr(dense_surfaces, 'refuse_mismatched_integrals',
                        lambda *a, **k: None)
    # the second call solves its own SCF: bit for bit on the recording BLAS,
    # the gradient class bar on another
    assert_same(guarded, exact.total_gradient(mol)[0], quantity='gradient',
                label='guarded against unguarded')


@pytest.mark.parametrize('cls', ['rpa', 'qp'])
def test_the_exact_tensor_surfaces_refuse_a_fitted_mean_field(cls,
                                                               monkeypatch):
    """`DenseRPASurface` and `QuasiparticleSurface` transform the exact
    (pq|rs): on a density-fitted mean field their force is refused, the
    energy (and the quasiparticle energy) still reported; on an unfitted
    one the force is bit for bit the one without the guard."""
    mol = water()

    def build(factory):
        if cls == 'rpa':
            return DenseRPASurface(mol, factory, numerics=Numerics())
        return QuasiparticleSurface(mol, factory, charge_change=-1, numerics=Numerics())

    fitted = build(df_rhf('cc-pvdz-jkfit'))
    with pytest.raises(ValueError, match='not be the derivative'):
        fitted.total_gradient(mol)
    assert np.isfinite(fitted.total_energy(mol))
    if cls == 'qp':
        assert np.isfinite(fitted.quasiparticle_energy(mol))

    exact = build(rhf)
    guarded = exact.total_gradient(mol)[0]
    monkeypatch.setattr(dense_surfaces, 'refuse_mismatched_integrals',
                        lambda *a, **k: None)
    # the second call solves its own SCF: bit for bit on the recording BLAS,
    # the gradient class bar on another
    assert_same(guarded, exact.total_gradient(mol)[0], quantity='gradient',
                label='guarded against unguarded')


# ------------------------------------------------------------- a cut span
#: H2/cc-pVDZ keeps 9 of its 10 overlap directions at this cut: the smallest
#: eigenvalue, 0.044, lies below it and the next, 0.075, above, so every
#: geometry of the stencils below keeps the same count (asserted).
SPAN_CUT = 0.06
SPAN_KEPT = 9


def rhf_in_span(mol):
    """`rhf` solved in the canonical span cut at this geometry, as the
    chains' factory confines every SCF (`span_confined`)."""
    mf = span_confined(scf.RHF(mol), SPAN_KEPT, SPAN_CUT)
    mf.conv_tol = SCF_TIGHT_CONV_TOL
    mf.conv_tol_grad = SCF_DIFFERENTIABLE_GRAD_TOL
    mf.max_cycle = 200
    mf.kernel()
    return mf


def stretched(mol, dz):
    c = mol.atom_coords().copy()
    c[1, 2] += dz
    return mol.set_geom_(c, unit='Bohr', inplace=False)


def test_a_cut_span_is_held_along_the_surface():
    """Every SCF a dense surface solves after its reference is solved in the
    reference's span (`span_held_factory`): the count of the cut at this
    geometry is the reference's, and the orbitals lie in the reference's AO
    span rather than in the one the cut would take here, which turns with
    the overlap."""
    mol = h2()
    surface = DenseBSESurface(mol, scf=rhf_in_span, numerics=Numerics())
    far = stretched(mol, FD_STEPS[0])
    assert canonical_span_size(far, SPAN_CUT) == SPAN_KEPT
    _, mf = surface.mean_field(far)
    assert mf.span['frozen'] and mf.mo_coeff.shape[1] == SPAN_KEPT
    basis = rhf_in_span(mol).span_basis
    S = far.intor('int1e_ovlp')
    # the orbitals' AO coefficients, projected on the reference span
    inside = basis @ np.linalg.solve(basis.T @ S @ basis, basis.T @ S @ mf.mo_coeff)
    assert np.max(np.abs(inside - mf.mo_coeff)) < 1e-10


@pytest.mark.parametrize('make', (
    lambda mol: DenseBSESurface(mol, 'BSEtda@GW', scf=rhf_in_span, numerics=Numerics()),
    lambda mol: DenseBSESurface(mol, scf=rhf_in_span, numerics=Numerics()),
    lambda mol: DenseRPASurface(mol, rhf_in_span, numerics=Numerics()),
    lambda mol: QuasiparticleSurface(mol, rhf_in_span, charge_change=-1,
                                     numerics=Numerics())),
    ids=('bse_tda', 'bse', 'rpa_ground', 'ionization'))
def test_the_gradient_in_a_cut_span_is_the_derivative_of_the_energy(make):
    """On a mean field of 9 orbitals in 10 AOs the dense surfaces size their
    MO arrays by the mean field and hold its span: the force is the slope of
    the energy, as in the full basis. Re-cutting at every geometry instead
    misses the span's turning (1e-3 Ha/Bohr on HCN cc-pVDZ)."""
    mol = h2()
    for h in FD_STEPS:
        assert canonical_span_size(stretched(mol, h), SPAN_CUT) == SPAN_KEPT
        assert canonical_span_size(stretched(mol, -h), SPAN_CUT) == SPAN_KEPT
    surface = make(mol)
    g_analytic, _, _ = surface.total_gradient()
    g_fd, ratio = richardson(surface)
    assert abs(ratio - 4.0) < FD_ORDER_TOL * 4.0, ratio
    assert np.max(np.abs(g_analytic - g_fd)) < FD_TOL, (
        np.max(np.abs(g_analytic - g_fd)))


def test_the_four_index_integrals_of_a_cut_mean_field_are_its_orbitals():
    """`mo_eri` is (pq|rs) over the mean field's orbitals, not over the AOs."""
    mol = h2()
    mf = rhf_in_span(mol)
    eri = mo_eri(mf, mol)
    assert eri.shape == (SPAN_KEPT,) * 4
    C = mf.mo_coeff
    full = np.einsum('pqrs,pi,qj,rk,sl->ijkl', mol.intor('int2e'), C, C, C, C)
    assert np.max(np.abs(eri - full)) < 1e-12


def test_a_mean_field_handed_in_is_held_to_the_span():
    """A mean field handed to the surface is used as it is when it lies in the
    surface's span (the reference's own), and solved again in that span when
    it was cut at its own geometry: the energy is then the one the surface's
    own SCF gives there, so a walk that hands its mean fields in stands on
    the surface the force differentiates."""
    mol = h2()
    surface = DenseBSESurface(mol, 'BSEtda@GW', scf=rhf_in_span, numerics=Numerics())
    mf0 = rhf_in_span(mol)
    assert surface._hold(mf0) is mf0
    far = stretched(mol, FD_STEPS[0])
    handed = rhf_in_span(far)
    assert not handed.span['frozen']
    assert abs(surface.total_energy(far, handed) - surface.total_energy(far)) < 1e-9


def test_the_reference_mean_field_does_not_depend_on_the_process_size(
        monkeypatch):
    """`tight_rhf` holds the integrals in memory by the molecule's size
    against max_memory alone: a process that already holds more than
    max_memory gets the same bits (on one thread)."""
    mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)
    alone = dense_surfaces.tight_rhf(mol)
    monkeypatch.setattr(lib, 'current_memory', lambda: (1e7, 1e7))
    large = dense_surfaces.tight_rhf(mol)
    assert large._eri is not None
    if lib.num_threads() > 1:
        # Threaded J/K sums move the last bits between any two runs (2e-13).
        assert abs(large.e_tot - alone.e_tot) < 1e-12
        return
    assert large.e_tot == alone.e_tot
    assert np.array_equal(large.mo_coeff, alone.mo_coeff)


def test_a_direct_reference_mean_field_has_the_in_memory_forces(
        monkeypatch):
    """Too large for memory, `tight_rhf` rebuilds J and K in full every
    cycle; its energy and forces sit on the in-memory ones."""
    mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)
    held = dense_surfaces.tight_rhf(mol)
    forces = held.nuc_grad_method().kernel()
    monkeypatch.setattr(dense_surfaces, 'SCF_INCORE_MEMORY_FRACTION', 0.0)
    monkeypatch.setattr(lib, 'current_memory', lambda: (1e7, 1e7))
    direct = dense_surfaces.tight_rhf(mol)
    assert direct._eri is None and not direct.direct_scf
    assert direct.converged
    assert abs(direct.e_tot - held.e_tot) < 1e-12
    moved = np.abs(direct.nuc_grad_method().kernel() - forces).max()
    assert moved < 1e-12, moved
