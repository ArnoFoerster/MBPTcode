"""The auxiliary-boson expansion must BE the exact boson set when complete.

That is the sharp gate, and it needs no physics: build three-index factors of
full rank, so the auxiliary basis spans the whole particle-hole space, and the
compressed dRPA must then reproduce the full Casida one to machine precision.
Anything else is an error in the projection, not an approximation.

The second gate is the one that distinguishes this route from a fit. Truncating
the EXACT bosons to the M lowest is hopeless -- measured on water, 48 of 95
still leave the self-energy 37 meV out -- because the coupling weight is spread
across the spectrum. The AB basis is not a subset of those bosons but a smaller
space the whole dRPA is re-solved in, and its truncation converges smoothly.
"""
import numpy as np
import pytest

from src.SingleReference.GW.auxiliary_bosons import (ab_basis, ab_bosons,
                                                     ab_couplings,
                                                     ab_from_factors,
                                                     exact_bosons,
                                                     exact_from_factors)
from src.SingleReference.GW.sum_over_poles import sigma_sop
from tests.molecules import WATER_ROUNDED

EPS = np.array([-0.90, -0.62, -0.35, 0.18, 0.44, 0.83, 1.25, 1.70])
NOCC = 3
NVIRT = len(EPS) - NOCC
N_OV = NOCC * NVIRT


def factors(naux, seed=5, scale=0.05):
    """C_ov of shape (naux, n_ov); full row rank when naux <= n_ov."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((naux, N_OV)) * scale


def ph_energies():
    return (EPS[NOCC:][None, :] - EPS[:NOCC][:, None]).ravel()


def test_the_basis_is_orthonormal():
    c_ab = ab_basis(factors(N_OV + 4))
    assert np.abs(c_ab.T @ c_ab - np.eye(c_ab.shape[1])).max() < 1e-10


def test_a_complete_basis_reproduces_the_full_casida_solve():
    """naux >= n_ov and full rank: the AB space IS the particle-hole space."""
    c_ov, d = factors(N_OV + 6), ph_energies()
    c_ab = ab_basis(c_ov)
    assert c_ab.shape[1] == N_OV, f'basis is not complete: {c_ab.shape[1]}'
    om_ab, _ = ab_bosons(c_ov, d, c_ab)
    om_ex, _ = exact_bosons(c_ov, d)
    assert np.abs(np.sort(om_ab) - np.sort(om_ex)).max() < 1e-10
    bp = factors(N_OV + 6, seed=9)[:, :len(EPS)]
    omega = -0.5
    s_ab = sigma_sop(omega, *reversed(ab_from_factors(bp, c_ov, d, c_ab=c_ab)),
                     eps=EPS, nocc=NOCC, check=False)
    s_ex = sigma_sop(omega, *reversed(exact_from_factors(bp, c_ov, d)),
                     eps=EPS, nocc=NOCC, check=False)
    assert abs(s_ab - s_ex) < 1e-10, f'{s_ab} vs {s_ex}'


def test_the_gate_can_fail():
    """A basis one direction short must NOT reproduce the full solve."""
    c_ov, d = factors(N_OV + 6), ph_energies()
    short = ab_basis(c_ov, n_bosons=N_OV - 1)
    om_short, _ = ab_bosons(c_ov, d, short)
    om_ex, _ = exact_bosons(c_ov, d)
    assert om_short.size == N_OV - 1
    assert np.abs(np.sort(om_short) - np.sort(om_ex)[:N_OV - 1]).max() > 1e-8


def test_truncation_converges_rather_than_scattering():
    """The distinguishing property: more bosons is monotonically better.

    Keeping the M lowest EXACT bosons does not have it -- benzene goes 11 meV
    out at M = 8 and 103 meV at M = 48 -- which is why a compression has to
    re-solve in a smaller space rather than select from the big one.
    """
    c_ov, d = factors(N_OV + 6), ph_energies()
    bp = factors(N_OV + 6, seed=9)[:, :len(EPS)]
    omega = -0.5
    exact = sigma_sop(omega, *reversed(exact_from_factors(bp, c_ov, d)),
                      eps=EPS, nocc=NOCC, check=False)
    errs = []
    for n in (3, 6, 9, 15):
        poles, amp = ab_from_factors(bp, c_ov, d, n_bosons=n)
        assert poles.size == n
        errs.append(abs(sigma_sop(omega, amp, poles, EPS, NOCC, check=False)
                        - exact))
    assert all(b <= a * 1.5 for a, b in zip(errs, errs[1:])), errs
    assert errs[-1] < errs[0] / 10.0, errs


@pytest.mark.parametrize('n_bosons', [6, 12])
def test_amplitudes_are_squared_couplings_in_the_sop_layout(n_bosons):
    """`sigma_sop` must serve this route without knowing which one it is."""
    c_ov, d = factors(N_OV + 6), ph_energies()
    bp = factors(N_OV + 6, seed=9)[:, :len(EPS)]
    c_ab = ab_basis(c_ov, n_bosons=n_bosons)
    om, xy = ab_bosons(c_ov, d, c_ab)
    w = ab_couplings(bp, c_ov, c_ab, xy)
    poles, amp = ab_from_factors(bp, c_ov, d, c_ab=c_ab)
    assert amp.shape == (n_bosons, len(EPS))
    assert np.abs(amp - (w ** 2).T).max() < 1e-12
    assert np.all(amp >= 0.0), 'squared couplings cannot be negative'


#: How far from the contour (meV) the AB route and the fitted pole model may
#: put water's oxygen 1s. Measured: AB 4e-5 meV; the fit, whose least squares
#: eliminates the amplitudes, -6.03 meV at M = 12, the default. A fit that ran
#: the full least squares instead lost two directions to its rank cut at
#: M = 24 and missed the state by 106 eV, which this bar fails.
#:
#: At M = 24 rounding decides which poles the fit keeps, 17 to 24 of them.
#: Over 300 changes of the input in its last digit it lands between -10.6 and
#: 13.5 meV, three of them beyond the bar, where M = 12 gives -6.03 meV every
#: time (nothing moves by 0.01 meV up to M = 16). One fit is therefore one
#: draw, and M = 24 is judged by the middle one of CORE_STATE_DRAWS: -6.8 to
#: -0.5 meV over 33 such sets. The HOMO and the LUMO stay within 1e-4 meV of
#: the contour at both counts; only a state this far outside the compression
#: wall scatters, and the pole condition keeps those out of production.
CORE_STATE_BAR_MEV = 10.0
CORE_STATE_DRAWS = 9


def test_a_core_state_is_reached_by_the_bosons_and_by_the_fit():
    """Water's oxygen 1s, many gaps outside the compression wall, against the
    contour: the AB route, the fitted pole model at M = 12, and its middle
    answer over CORE_STATE_DRAWS last-digit changes of the input at M = 24
    land within CORE_STATE_BAR_MEV. The pole condition still excludes the
    state from the production route; this is the fit's conditioning, not that
    guard."""
    pyscf = pytest.importorskip('pyscf')
    from pyscf import gto, scf
    from src.Base.numerics.constants import HARTREE_TO_MEV
    from src.Base.pyscf.pyscf_interface import get_density_fitting_coefficients
    from src.Base.utils.grids.grids import gauss_legendre_grid, gap_scaled_w0
    from src.Base.orbital_spaces import get_occ_virt_indices
    from src.SingleReference.GW.contour_deformation import (qp_energy_cd,
                                                            wc_explicit)
    from src.Base.orbital_spaces import ov_energies
    from src.SingleReference.GW.sum_over_poles import (compressible,
                                                       qp_energy_sop,
                                                       sop_from_wc)
    mol = gto.M(atom=WATER_ROUNDED,
                basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol).density_fit().run(conv_tol=1e-10)
    eps = np.asarray(mf.mo_energy, float)
    nocc = mol.nelectron // 2
    b = get_density_fitting_coefficients(mol, mf, representation='spatial')
    occ, virt = get_occ_virt_indices(eps, nocc)
    c_ov = b[:, occ, :][:, :, virt].reshape(b.shape[0], -1)
    d = ov_energies(eps, nocc)
    nu, wt = gauss_legendre_grid(48, gap_scaled_w0(eps, nocc))
    p = 0                                              # the oxygen 1s
    bp = b[:, p, :]
    wc = wc_explicit(bp, c_ov, d, nu)
    w_cd, _, _ = qp_energy_cd(p, bp, eps, nocc, nu, wt, wc=wc, C_ov=c_ov)
    ok, reach = compressible(w_cd, eps, nocc)
    assert not ok and reach > 10.0, f'the 1s should be far outside: {reach}'
    poles, amp = ab_from_factors(bp, c_ov, d)
    w_ab, _ = qp_energy_sop(p, amp, poles, eps, nocc)
    assert abs(w_ab - w_cd) * HARTREE_TO_MEV < CORE_STATE_BAR_MEV, (
        f'AB on the core state: {(w_ab - w_cd) * HARTREE_TO_MEV:.1f} meV')
    rng = np.random.default_rng(0)
    eps_f = np.finfo(float).eps
    for n_poles, draws in ((12, 1), (24, CORE_STATE_DRAWS)):
        missed = []
        for k in range(draws):
            moved = wc * (1.0 + eps_f * rng.standard_normal(wc.shape) * (k > 0))
            sop_poles, sop_amp = sop_from_wc(moved, nu, eps, nocc,
                                             n_poles=n_poles)
            w_sop, _ = qp_energy_sop(p, sop_amp, sop_poles, eps, nocc)
            missed.append((w_sop - w_cd) * HARTREE_TO_MEV)
        assert abs(np.median(missed)) < CORE_STATE_BAR_MEV, (
            f'the {n_poles}-pole fit on the core state, meV: '
            + ' '.join(f'{m:.1f}' for m in missed))
