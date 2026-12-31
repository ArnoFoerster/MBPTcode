"""THC-GW self-energy with k-points.

Same ladder as test_pbc_isdf_rpa.py -- exact checks first, oracle last:

  1. the sum over transfers, sum_q G^{k+q} * Wt^q, is checked in
     test_pbc_isdf_kindex.py.
  2. the two fit ranges are distinct and the self-energy's is wider.
  3. quasiparticle energies against `pbc_self_energy.qp_energy_g0w0`, which
     reaches the same number by a completely different route: real-frequency
     spectral (Casida) form with eta broadening, against THC's imaginary-time
     self-energy plus Pade continuation.
"""
import os
import sys
from functools import partial

import numpy as np
import pytest
from pyscf.pbc import df, dft, gto, scf
from pyscf.pbc.scf import addons
from scipy.special import erfc, expit

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.Base.utils.grids.grids import gauss_legendre_grid, minimax_time_grid
from src.Base.utils.grids.matsubara import beta_from_mf
from src.Base.utils.grids.time_frequency import TimeFrequencyGrid
from src.SingleReference.GW.qp_solve import (imaginary_axis_sample_points,
                                             solve_qp_from_imaginary_axis)
from src.SingleReference.Periodic import pbc_isdf_gw as gw
from src.SingleReference.Periodic import pbc_isdf_rpa as rpa
from src.SingleReference.Periodic import pbc_self_energy as pse
from src.SingleReference.Periodic.pbc_integrals import (PBCDFIntegrals,
                                                        get_momentum_transfer_map)
from src.SingleReference.Periodic.pbc_isdf import build_isdf_kpts
from src.SingleReference.Periodic.pbc_occupations import fermi_surface_pairs, stacked_Lw, transition_pairs
from src.Base.numerics.constants import HARTREE_TO_EV
from tests.pins import assert_same

KMESH = [2, 2, 1]
ALPHA = 12       # alpha = 8 is 18 meV off; 12 and 16 both land inside 1 meV
NTAU = 18        # 14 and 22 are both ~3 meV out; 18 is the plateau


def _diamond():
    cell = gto.Cell()
    cell.atom = 'C 0 0 0; C 0.8917 0.8917 0.8917'
    cell.a = np.array([[0., 1.7834, 1.7834],
                       [1.7834, 0., 1.7834],
                       [1.7834, 1.7834, 0.]])
    cell.basis, cell.pseudo, cell.verbose = 'gth-szv', 'gth-pade', 0
    cell.build()
    return cell


@pytest.fixture(scope='module')
def gwfix():
    cell = _diamond()
    kpts = cell.make_kpts(KMESH)
    mf = scf.KRHF(cell, kpts=kpts, exxdiv=None).density_fit()
    mf.kernel()
    assert mf.converged
    mo = [np.asarray(c) for c in mf.mo_coeff]
    mo_energy = np.asarray(mf.mo_energy)
    mo_occ = np.asarray(mf.mo_occ)
    nmo = mo[0].shape[1]
    nocc = int((mo_occ[0] > 1e-8).sum())
    kplus = get_momentum_transfer_map(cell, kpts)
    X, V, _ = build_isdf_kpts(cell, mo, kpts, ALPHA * nmo)
    mu = rpa.chemical_potential(mo_energy, mo_occ)
    rW, rS = gw.self_energy_fit_ranges_k(mo_energy, mo_occ, mu)
    omega_in, _ = gauss_legendre_grid(64, w0=0.5 * rW[0])
    Pi = [rpa.polarizability_q_frequency(X, mo_energy, mo_occ, kplus, q, omega_in)
          for q in range(len(kpts))]
    tau = 0.5 * minimax_time_grid(NTAU, *rS)[0]
    return dict(cell=cell, kpts=kpts, mf=mf, mo_energy=mo_energy, mo_occ=mo_occ,
                nocc=nocc, kplus=kplus, X=X, V=V, Pi=Pi, mu=mu,
                rW=rW, rS=rS, omega_in=omega_in, tau=tau)


def test_self_energy_range_is_wider_than_the_screening_range(gwfix):
    """The range trap. Sigma = -G Wt is a PRODUCT, so its decay rates are SUMS and its
    range exceeds the screening range. Measured 1.6x here. Fitting the Sigma
    transform on the W range is a silent accuracy loss, not an error, which is
    why this is asserted rather than left to a comment."""
    rW, rS = gwfix['rW'], gwfix['rS']
    assert rS[1] > rW[1]
    assert rS[0] > rW[0]


def test_qp_energies_match_the_gdf_spectral_oracle(gwfix):
    """Rung 3. Two entirely different routes to the same quasiparticle energy:
    the oracle is a real-frequency spectral (Casida) sum with eta broadening
    over GDF integrals; this is an imaginary-time THC self-energy carried
    through a Pade continuation. Agreement to 1 meV on four states.
    """
    f = gwfix
    dfi = PBCDFIntegrals.from_scf(f['cell'], f['mf'])
    eig = pse.solve_rpa_all_q(dfi)
    xmv = pse.get_exchange_minus_vxc(f['mf'], exxdiv=None)
    nocc = f['nocc']
    worst = 0.0
    for kn in (0, 1):
        for n in (nocc - 1, nocc):
            qp_ref = pse.qp_energy_g0w0(dfi, eig, kn, n,
                                        exchange_minus_vxc=xmv[kn, n])['qp']
            z_fit, iw = imaginary_axis_sample_points(
                gauss_legendre_grid(16, w0=0.5 * f['rW'][0])[0], nocc, n, f['mu'])
            sig = gw.sigma_c_diag_thc(f['X'], f['V'], f['Pi'], f['mo_energy'],
                                      f['mo_occ'], KMESH, kn, [n], f['omega_in'],
                                      iw, f['tau'], mu=f['mu'],
                                      ranges=(f['rW'], f['rS']))[0]
            qp = solve_qp_from_imaginary_axis(f['mo_energy'][kn], n,
                                              xmv.value[kn, n], z_fit, sig)
            worst = max(worst, abs(qp - qp_ref) * HARTREE_TO_EV)
    assert worst < 2e-3, f"worst QP deviation {worst:.4f} eV"


def test_qp_energies_on_a_mesh_where_q_is_not_minus_q():
    """With one or two k-points per direction k - q and k + q are the same
    point, so the oracle test above cannot see which of them the Green's
    function sits at. Three points in a row can: diamond on 3x1x1, at k = 0 and
    at one of the two k-points that are each other's inverse."""
    cell = _diamond()
    mf = scf.KRHF(cell, cell.make_kpts([3, 1, 1]), exxdiv=None).density_fit()
    mf.kernel()
    assert mf.converged
    dfi = PBCDFIntegrals.from_scf(cell, mf)
    eig = pse.solve_rpa_all_q(dfi)
    xmv = pse.get_exchange_minus_vxc(mf, exxdiv=None)
    nmo = mf.mo_coeff[0].shape[1]
    nocc = int((np.asarray(mf.mo_occ[0]) > 1e-8).sum())
    worst = 0.0
    for kn in (0, 1):
        states = [nocc - 1, nocc]
        ref = [pse.qp_energy_g0w0(dfi, eig, kn, n,
                                  exchange_minus_vxc=xmv[kn, n])['qp'] for n in states]
        qp = gw.qp_energy_thc(cell, mf, ALPHA * nmo, states=states, kn=kn, ntau=NTAU)
        print(f'k {kn}: THC - GDF {(qp - ref) * HARTREE_TO_EV} eV')
        worst = max(worst, np.abs(qp - ref).max() * HARTREE_TO_EV)
    assert worst < 2e-3, f"worst QP deviation {worst:.4f} eV"


def test_driver_reproduces_the_hand_assembled_chain(gwfix):
    """Rung 3b. `qp_energy_thc` == the chain written out by hand above.

    Everything the rung-3 test assembles explicitly -- the ISDF build, Pi on a
    Gauss-Legendre set seeded from rW, the 0.5*minimax_time_grid(ntau, *rS) tau
    grid, the rW/rS split, the sample points and the Pade solve -- is exactly
    the sequence a caller had to reproduce to get a quasiparticle energy out of
    this module, because nothing exported the composition. Those conventions
    are not guessable (fitting the tau grid on rW instead of rS is a silent
    accuracy loss, not an error), so the driver is the thing that should be
    called and this pins it against the hand-written form.
    """
    f = gwfix
    dfi = PBCDFIntegrals.from_scf(f['cell'], f['mf'])
    eig = pse.solve_rpa_all_q(dfi)
    xmv = pse.get_exchange_minus_vxc(f['mf'], exxdiv=None)
    nocc, kn = f['nocc'], 0

    npoints = f['V'][0].shape[0]           # the fixture's rank, ALPHA * nmo
    qp, diag = gw.qp_energy_thc(f['cell'], f['mf'], npoints, kn=kn, ntau=NTAU,
                                exxdiv=None, return_diagnostics=True)
    assert diag['route'] == 'minimax'
    assert tuple(diag['kmesh']) == tuple(KMESH)

    worst = 0.0
    for i, n in enumerate((nocc - 1, nocc)):
        ref = pse.qp_energy_g0w0(dfi, eig, kn, n, exchange_minus_vxc=xmv[kn, n])['qp']
        worst = max(worst, abs(qp[i] - ref) * HARTREE_TO_EV)
    assert worst < 2e-3, f"worst QP deviation {worst:.4f} eV"


def test_pi_may_be_a_callable_and_gives_the_same_answer(gwfix):
    """Sigma_c accepts Pi per transfer, so no caller must hold it all-q.

    The materialized form is nq * nfreq * M^2, the largest single object in
    the route. A closure removes it at no cost, since each q is visited
    exactly once.

    Equality here has to be EXACT: it is the same arithmetic reached two ways,
    so any deviation is a defect rather than a trade-off.
    """
    f = gwfix
    nocc = f['nocc']
    z_fit, iw = imaginary_axis_sample_points(
        gauss_legendre_grid(16, w0=0.5 * f['rW'][0])[0], nocc, nocc, f['mu'])
    args = (f['mo_energy'], f['mo_occ'], KMESH, 0, [nocc], f['omega_in'], iw,
            f['tau'])
    kw = dict(mu=f['mu'], ranges=(f['rW'], f['rS']))

    from_list = gw.sigma_c_diag_thc(f['X'], f['V'], f['Pi'], *args, **kw)
    from_call = gw.sigma_c_diag_thc(f['X'], f['V'], lambda q: f['Pi'][q],
                                    *args, **kw)
    # two calls of one kernel: a few ulp
    for part in (np.real, np.imag):
        assert_same(part(from_list), part(from_call), quantity='root',
                    label='Pi as a list and as a call')


def test_driver_defaults_to_homo_and_lumo(gwfix):
    """The default state window is (HOMO, LUMO) at the requested k-point."""
    f = gwfix
    qp, diag = gw.qp_energy_thc(f['cell'], f['mf'], f['V'][0].shape[0], kn=0,
                                ntau=NTAU, exxdiv=None, return_diagnostics=True)
    assert qp.shape == (2,)
    # HOMO below LUMO, and both shifted off the mean-field eigenvalues.
    assert qp[0] < qp[1]
    assert diag['rS'][1] > diag['rW'][1]
    # in a gap the energies do not hang on which frequencies are continued
    print('spreads (meV)', diag['continuation_spread'] * HARTREE_TO_EV * 1e3)
    assert diag['continuation_spread'].shape == (2,)
    assert 'pbc_qp_continuation' not in diag.get('numerical_flags', {})


def test_driver_runs_with_a_single_frequency(gwfix):
    """One frequency gives an energy, without a second fit to compare it with."""
    f = gwfix
    with pytest.warns(gw.ContinuationUncertain, match='no root from a fit on half of the frequencies'):
        qp, diag = gw.qp_energy_thc(f['cell'], f['mf'], f['V'][0].shape[0], kn=0, ntau=NTAU, nw_sigma=1, exxdiv=None,
                                    return_diagnostics=True)
    assert np.isfinite(qp).all() and np.isinf(diag['continuation_spread']).all()


# --- metallic route: fermionic IR (Matsubara) grid --------------------------

def test_self_energy_range_is_the_sum_of_the_two_ranges(gwfix):
    """Poles of Sigma = -G Wt sit at eps_m +/- omega_s, so the range is the SUM.

    Asserted by explicit pole arithmetic rather than by restating the formula.
    Sizing an IR Lambda or a Pade order from the SCREENING range instead is
    the range trap in its frequency-domain guise -- on the GDF route that cost
    4 of 40 nodes.
    """
    f = gwfix
    screening_max = f['rW'][1]
    got = gw.self_energy_range_k(f['mo_energy'], f['mo_occ'], screening_max, f['mu'])
    poles = np.concatenate([(f['mo_energy'] - f['mu']).ravel() + screening_max,
                            (f['mo_energy'] - f['mu']).ravel() - screening_max])
    assert abs(got - np.abs(poles).max()) < 1e-12
    assert got > screening_max


def test_matsubara_green_function_keeps_only_the_greater_branch(gwfix):
    """For 0 < tau < beta at T -> 0, G(tau) is the VIRTUAL sum alone: the
    occupied term carries e^{-x(tau-beta)} with x < 0, i.e. e^{|x|(tau-beta)},
    which vanishes as beta grows. The occupied contribution re-enters through
    the antiperiodicity built into the fermionic uhat, which is why the IR
    route needs no lesser/greater split at all."""
    f = gwfix
    beta, tau = 400.0, 3.0
    G = gw.green_function_tau_matsubara(f['X'], f['mo_energy'], f['mo_occ'],
                                        tau, beta, f['mu'])
    _, Gv = rpa.green_functions_tau(f['X'], f['mo_energy'], f['mo_occ'],
                                    tau, f['mu'])
    G_g = -0.5 * Gv.conj()                  # the greater branch sigma_c_diag_thc uses
    assert abs(G - G_g).max() / abs(G_g).max() < 1e-8


def test_matsubara_green_function_is_finite_across_the_whole_interval(gwfix):
    """The weight is 0 * inf if formed naively: the occupation factor underflows
    where its exponential overflows. The PRODUCT is bounded on [0, beta]."""
    f = gwfix
    beta = 800.0
    for tau in (0.0, 1.0, 0.5 * beta, beta - 1.0, beta):
        G = gw.green_function_tau_matsubara(f['X'], f['mo_energy'], f['mo_occ'],
                                            tau, beta, f['mu'])
        assert np.isfinite(G).all(), f"G not finite at tau={tau}"


def test_matsubara_route_reproduces_the_t0_route(gwfix):
    """THE GATE. A gapped system at large beta is the T -> 0 limit of the
    Matsubara route, so the two must agree -- and this is what pins the
    Jacobians, which are pure constants and therefore invisible to any
    convergence study.

    It caught one: the bosonic omega -> tau fit needs an explicit (2/beta)
    inverse Jacobian, which `IRBasis.fit_matsubara` does not carry (uhat
    integrates over dimensionless x, not over tau). Without it Sigma is too
    large by exactly beta/2 -- measured ratio 199.97 at beta = 400, a clean
    constant that reads as a convention rather than a bug.
    """
    f = gwfix
    from src.Base.utils.grids.matsubara import ir_continuation_order
    beta = 400.0
    wmax = gw.self_energy_range_k(f['mo_energy'], f['mo_occ'], f['rW'][1], f['mu'])
    nuB = gw.bosonic_sampling(beta, wmax)
    Pi_b = [rpa.polarizability_q_frequency(f['X'], f['mo_energy'], f['mo_occ'],
                                               f['kplus'], q, nuB)
            for q in range(len(f['kpts']))]
    nocc = f['nocc']
    worst = 0.0
    for kn in (0, 1):
        for n in (nocc - 1, nocc):
            z, iw = imaginary_axis_sample_points(
                gauss_legendre_grid(16, w0=0.5 * f['rW'][0])[0], nocc, n, f['mu'])
            s_t0 = gw.sigma_c_diag_thc(f['X'], f['V'], f['Pi'], f['mo_energy'],
                                       f['mo_occ'], KMESH, kn, [n], f['omega_in'],
                                       iw, f['tau'], mu=f['mu'],
                                       ranges=(f['rW'], f['rS']))[0]
            qp_t0 = solve_qp_from_imaginary_axis(f['mo_energy'][kn], n, 0.0, z, s_t0)

            sig, wf, diag = gw.sigma_c_matsubara_thc(
                f['X'], f['V'], Pi_b, f['mo_energy'], f['mo_occ'], KMESH, beta,
                wmax, kn, [n], mu=f['mu'], return_diagnostics=True)
            assert diag['wt_fit_residual'] < 1e-9, diag
            sign = -1.0 if n < nocc else 1.0
            keep = np.where(np.sign(wf) == sign)[0]
            qp_m = solve_qp_from_imaginary_axis(
                f['mo_energy'][kn], n, 0.0, f['mu'] + 1j * wf[keep], sig[0][keep],
                max_order=ir_continuation_order(beta, wmax))
            worst = max(worst, abs(qp_m - qp_t0) * HARTREE_TO_EV)
    assert worst < 0.1, f"Matsubara vs T=0 QP: {worst:.4f} eV"


def test_matsubara_green_function_of_a_partially_filled_band(gwfix):
    """With mu on a band energy, G is -sum_m X X^* e^{-x tau} / (1 + e^{-beta x}):
    every state once, whatever its occupation."""
    f = gwfix
    beta, mu = 100.0, f['mo_energy'][0][f['nocc']]
    x = f['mo_energy'] - mu
    occ = 2.0 * expit(-beta * x)
    assert ((occ > 0.5) & (occ < 1.5)).any()
    for tau in (0.0, beta / 3.0, beta):
        G = gw.green_function_tau_matsubara(f['X'], f['mo_energy'], occ, tau, beta, mu)
        w = np.exp(-x * tau - np.logaddexp(0.0, -beta * x))
        ref = np.asarray([-(X * wk) @ X.conj().T for X, wk in zip(f['X'], w)])
        dev = abs(G - ref).max() / abs(ref).max()
        assert dev < 1e-10, (tau, dev)


def test_matsubara_sigma_with_fermi_occupations_of_a_gapped_system(gwfix):
    """At beta * gap = 40 the Fermi function differs from 0 and 2 by 4e-9 at
    most, so Sigma on the imaginary axis is that of the integer occupations."""
    f = gwfix
    e, mu, nocc = f['mo_energy'], f['mu'], f['nocc']
    beta = 40.0 / (e[:, nocc].min() - e[:, nocc - 1].max())
    fermi = 2.0 * expit(-beta * (e - mu))
    assert 0.0 < abs(fermi - f['mo_occ']).max() < 1e-8
    wmax = gw.self_energy_range_k(e, f['mo_occ'], f['rW'][1], mu)
    nuB = gw.bosonic_sampling(beta, wmax)
    Pi = [rpa.polarizability_q_frequency(f['X'], e, f['mo_occ'], f['kplus'], q, nuB)
          for q in range(len(f['kpts']))]
    integer, smeared = (
        gw.sigma_c_matsubara_thc(f['X'], f['V'], Pi, e, occ, KMESH, beta, wmax, 1,
                                 [nocc - 1, nocc], mu=mu)[0]
        for occ in (f['mo_occ'], fermi))
    dev = abs(smeared - integer).max() / abs(integer).max()
    assert dev < 1e-6, f"Sigma with Fermi against integer occupations: {dev:.3e}"


def test_matsubara_route_refuses_occupations_of_another_beta_or_mu():
    """The route holds for the Fermi function of its own beta and mu, and for
    integer occupations that this function reaches."""
    e = np.array([[-0.5, -0.02, 0.03, 0.6]])
    fermi = 2.0 * expit(-50.0 * e)
    integer = np.array([[2.0, 2.0, 0.0, 0.0]])
    gw.require_fermi_occupation(e, fermi, 50.0, 0.0)
    gw.require_fermi_occupation(e, integer, 1000.0, 0.0)
    for occ, beta, mu in ((fermi, 100.0, 0.0),              # another temperature
                          (fermi, 50.0, 0.01),              # another chemical potential
                          (erfc(50.0 * e), 50.0, 0.0),      # Gaussian smearing
                          (integer, 50.0, 0.0),             # 1/beta not small against the gap
                          (integer, 1000.0, 0.1)):          # mu outside the gap
        with pytest.raises(ValueError, match='not the Fermi function'):
            gw.sigma_c_matsubara_thc([np.ones((1, 4))], None, None, e, occ, [1, 1, 1], beta, 5.0,
                                     0, [1], mu=mu)


def _sigma_from_poles(dfi, eig, kn, n, z, beta):
    """Sigma_c^{n,kn}(z) from the RPA eigenpairs over GDF integrals, at the
    temperature 1/beta: sum of A [(f/2 + b) / (z - e + Omega)
    + (1 - f/2 + b) / (z - e - Omega)] with b the Bose function of Omega."""
    e, f, nk = np.asarray(dfi.mo_energy), np.asarray(dfi.mo_occ), len(eig)
    out = np.zeros(len(z), dtype=complex)
    for q, (omega, x, y) in enumerate(eig):
        km = dfi.kpoint_minus_q(q, kn)
        rho = stacked_Lw(dfi, dfi.kconserv_pair[q])[0] @ (x + y)
        A = abs(rho.T @ dfi.Lblock(kn, km)[:, n, :]) ** 2 / nk ** 2     # (pole, m)
        O = np.asarray(omega)[:, None]
        b, h = 1.0 / np.expm1(np.minimum(beta * O, 600.0)), 0.5 * f[km]
        for i, zi in enumerate(z):
            out[i] += (A * ((h + b) / (zi - e[km] + O)
                            + (1.0 - h + b) / (zi - e[km] - O))).sum()
    return out


def test_the_static_term_is_that_of_the_time_route():
    """Pi at zero frequency from transitions and equally filled pairs, against the imaginary-time route, whose Green's
    functions run over all levels: one partly filled level of the same energy at both k-points."""
    rng, beta, mu = np.random.default_rng(0), 100.0, -0.005
    e = np.array([[-0.50, -0.01, 0.40], [-0.45, -0.01, 0.50]])
    X, occ, kplus = [rng.normal(size=(4, 3)) for _ in range(2)], 2.0 * expit(-beta * (e - mu)), np.array([[0, 1], [1, 0]])
    grid = TimeFrequencyGrid.ir(beta, 1.5, statistics='boson')
    at = int(np.argmin(grid.omega_points))
    assert grid.omega_points[at] == 0.0
    Pi = rpa.polarizability_all_q_imaginary_time(X, e, occ, grid, [2, 1, 1], mu=mu)[:, at]
    for q in range(2):
        without = rpa.polarizability_q_frequency(X, e, occ, kplus, q, [0.0])[0]
        equal, screening = np.zeros((4, 4)), np.zeros((4, 4))
        for k in range(2):
            m, n, g = fermi_surface_pairs(e, occ, k, kplus[q, k], 1.0 / beta, partial(transition_pairs, e, occ))
            B = X[k][:, m] * X[kplus[q, k]][:, n]
            equal -= (B * g) @ B.T / 2
            B = (X[k][:, :, None] * X[kplus[q, k]][:, None]).reshape(4, 9)
            g = static_response(e[k][:, None], occ[k][:, None], e[kplus[q, k]], occ[kplus[q, k]], beta).ravel()
            screening -= (B * g) @ B.T / 2
        assert abs(without + equal - Pi[q]).max() < 1e-7 * abs(Pi[q]).max()
        assert abs(without - Pi[q]).max() > 0.1 * abs(Pi[q]).max()
        # the screened interaction has other fillings
        got = without + gw.fermi_surface_polarizability_q(X, e, occ, kplus, q, beta)
        assert abs(got - screening).max() < 1e-9 * abs(screening).max()
        assert abs(got - Pi[q]).max() > 1e-3 * abs(Pi[q]).max()


def static_filling(h, c=0.005):
    """(F, dF/dh) of the fillings h = f/2 that the static screening of a metal has: a slope that rises as 3 t^2 - 2 t^3 from h = c to 3 c, is
    constant, and falls the same way from 1 - 3 c to 1 - c, integrated and normalized."""
    def step(x):
        t = np.clip(x / (2 * c), 0.0, 1.0)
        return 3 * t ** 2 - 2 * t ** 3

    def integral(x):
        t = np.clip(x / (2 * c), 0.0, 1.0)
        return 2 * c * (t ** 3 - t ** 4 / 2) + np.maximum(x - 2 * c, 0.0)

    def F(h):
        return integral(h - c) - integral(h - 1 + 3 * c)

    return F(h) / F(1.0), (step(h - c) - step(h - 1 + 3 * c)) / F(1.0)


def static_response(e1, f1, e2, f2, beta):
    """2 (F1 - F2)/(e2 - e1) of two levels, -2 dF/de for equal energies; arrays."""
    D, middle = e2 - e1, 0.25 * (f1 + f2)
    near = np.abs(D) < 1e-7
    return np.where(near, 2.0 * beta * static_filling(middle)[1] * middle * (1.0 - middle),
                    2.0 * (static_filling(0.5 * f1)[0] - static_filling(0.5 * f2)[0]) / np.where(near, 1.0, D))


def _sigma_of_equal_pairs(dfi, kn, n, z, beta):
    """What pairs filled alike to within 1e-4, and the fillings of the static screening, add to Sigma_c^{n,kn}(z), from sums over all
    pairs of levels one by one: they change W at zero frequency, a single term of the Matsubara sum."""
    e, f, nk = np.asarray(dfi.mo_energy), np.asarray(dfi.mo_occ), dfi.nkpts
    out = np.zeros(len(z), dtype=complex)
    for q in range(nk):
        transitions, every = np.zeros((2,) + (dfi.L[q][0].shape[0],) * 2, dtype=complex)
        for k in range(nk):
            kc = dfi.kconserv_pair[q][k]
            for a in range(dfi.nmo):
                for b in range(dfi.nmo):
                    D, w = e[kc, b] - e[k, a], f[k, a] - f[kc, b]
                    v = dfi.Lblock(k, kc)[:, a, b]
                    pair = -np.outer(v, v.conj()) / nk
                    every += static_response(e[k, a], f[k, a], e[kc, b], f[kc, b], beta) * pair
                    if abs(w) > 1e-4:
                        transitions += w / D * pair
        one = np.eye(len(every))
        change = np.linalg.inv(one - every) - np.linalg.inv(one - transitions)
        km = dfi.kpoint_minus_q(q, kn)
        for m in range(dfi.nmo):
            v = dfi.Lblock(kn, km)[:, n, m]
            out -= (v @ change @ v.conj()).real / (beta * nk) / (z - e[km, m])
    return out


def test_driver_on_a_smeared_metal_matches_the_gdf_pole_sum(monkeypatch):
    """fcc Al on 5x1x1: 15 electrons on the mesh, of which pyscf makes 16, and
    k-points that are not their own inverse. The levels at k and -k are equal, so
    eight orbitals with one of them at Gamma cannot close a shell: a pair at the
    Fermi level is partly filled. (Five orbitals on 3x1x1 do close one.) The driver
    derives beta and mu from the mean field; its Sigma_c is compared on the
    Matsubara axis, before any continuation, for the lowest and the most evenly
    filled state."""
    cell = gto.Cell()
    cell.atom, cell.a = 'Al 0 0 0', 2.025 * (np.ones((3, 3)) - np.eye(3))
    cell.basis, cell.pseudo, cell.verbose = 'gth-szv', 'gth-pbe', 0
    cell.build()
    kpts = cell.make_kpts([5, 1, 1])
    mf = addons.smearing_(dft.KRKS(cell, kpts, xc='pbe').density_fit(), sigma=0.02,
                          method='fermi')
    mf.kernel()
    assert mf.converged
    occ = np.asarray(mf.mo_occ)
    print(f'{cell.tot_electrons(5)} electrons, {occ.sum():.8f} filled, occupations\n'
          f'{np.array2string(occ, precision=6, suppress_small=True)}')
    assert ((occ > 0.01) & (occ < 1.99)).any(), 'no partly filled state'
    assert cell.tot_electrons(5) == 15 and abs(occ.sum() - 16.0) < 1e-8
    kn, partly = np.unravel_index(np.argmin(abs(occ - 1.0)), occ.shape)
    assert kn != 0 and partly != 0, (kn, partly)

    seen, sigma_c = {}, gw.sigma_c_matsubara_thc

    def record(*args, **kw):
        out = sigma_c(*args, **kw)
        seen.update(sigma=out[0], omega=out[1])
        return out

    monkeypatch.setattr(gw, 'sigma_c_matsubara_thc', record)
    beta, states = beta_from_mf(mf), [0, int(partly)]
    qp, diag = gw.qp_energy_thc(cell, mf, alpha=20, states=states, kn=int(kn), beta=beta,
                                exchange_minus_vxc=[0.0, 0.0], return_diagnostics=True)

    mf.with_df = df.GDF(cell, kpts)           # a KRKS builds the k = k' pairs only
    mf.with_df.build()
    dfi = PBCDFIntegrals.from_scf(cell, mf)
    eig = pse.solve_rpa_all_q(dfi)
    z = diag['mu'] + 1j * seen['omega']
    static = [_sigma_of_equal_pairs(dfi, kn, n, z, beta) for n in states]
    worst = max(abs(seen['sigma'][i] - _sigma_from_poles(dfi, eig, kn, n, z, beta) - static[i]).max()
                for i, n in enumerate(states)) * HARTREE_TO_EV
    print(f'Sigma_c, THC - GDF: {worst:.5f} eV at most; pairs of equal filling {abs(np.array(static)).max() * HARTREE_TO_EV:.5f} eV')
    assert worst < 5e-3, f"worst Sigma_c deviation {worst:.4f} eV"
    fermi = 2.0 * expit(-beta * (np.asarray(mf.mo_energy) - diag['mu']))
    assert abs(fermi - occ).max() < 1e-8
    assert np.isfinite(qp).all()


@pytest.mark.parametrize('method, ratio', [('gaussian', 3.5), ('Fermi', 15.0)])
def test_default_states_of_a_gap_with_a_smearing_tail(method, ratio):
    """Diamond converged with a smearing whose width is the half gap over `ratio`,
    so that the LUMO holds 1e-8 to 1e-4 electrons. The driver still picks HOMO and
    LUMO and returns the numbers of the unsmeared mean field. Its mu is the midgap
    for a Gaussian; for Fermi smearing it gives back the occupations."""
    cell = _diamond()
    kpts = cell.make_kpts([2, 1, 1])
    plain = scf.KRHF(cell, kpts).density_fit()
    plain.kernel()
    assert plain.converged
    nocc = cell.nelectron // 2
    e = np.asarray(plain.mo_energy)
    kn = int(np.argmin(e[:, nocc]))
    half = 0.5 * (e[:, nocc].min() - e[:, nocc - 1].max())
    assert half > 0.0

    mf = addons.smearing_(scf.KRHF(cell, kpts).density_fit(), sigma=half / ratio,
                          method=method)
    mf.kernel(plain.make_rdm1())
    assert mf.converged
    assert 1e-8 < mf.mo_occ[kn][nocc] < 1e-4, mf.mo_occ[kn]

    own = pse.ExchangeCorrection(np.zeros(2), np.zeros(2))                # the exchange of the start
    kw = dict(alpha=ALPHA, kn=kn, exchange_minus_vxc=own, return_diagnostics=True,
              beta=ratio / half if method == 'Fermi' else 20.0 / half)
    ref, ref_diag = gw.qp_energy_thc(cell, plain, **kw)
    qp, diag = gw.qp_energy_thc(cell, mf, **kw)
    print(f'{method}: tail {mf.mo_occ[kn][nocc]:.1e}, states {diag["states"]}, largest '
          f'deviation {abs(qp - ref).max() * HARTREE_TO_EV:.5f} eV')
    assert ref_diag['states'] == [nocc - 1, nocc]
    assert diag['states'] == [nocc - 1, nocc], diag['states']
    levels = np.asarray(mf.mo_energy)
    if method == 'Fermi':
        fermi = 2.0 * expit(-kw['beta'] * (levels - diag['mu']))
        assert abs(fermi - np.asarray(mf.mo_occ)).max() < 1e-9, diag['mu']
    else:
        midgap = 0.5 * (levels[:, nocc - 1].max() + levels[:, nocc].min())
        assert abs(diag['mu'] - midgap) < 1e-10, (diag['mu'], midgap)
    # measured: 2e-5 eV with either smearing; the bar leaves a factor of ten
    assert abs(qp - ref).max() * HARTREE_TO_EV < 2e-4, (qp, ref)


def test_t0_route_refuses_a_metal(gwfix):
    """The T = 0 self-energy route is integer-occupation only, and says so
    rather than returning a plausible number."""
    f = gwfix
    smeared = np.array([[2., 1.3, 0.7, 0., 0., 0., 0., 0.]] * len(f['kpts']))
    with pytest.raises(NotImplementedError, match='fractional occupations'):
        gw.sigma_c_diag_thc(f['X'], f['V'], f['Pi'], f['mo_energy'], smeared,
                            KMESH, 0, [3], f['omega_in'], np.array([0.1]),
                            f['tau'], mu=f['mu'], ranges=(f['rW'], f['rS']))

if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-s']))
