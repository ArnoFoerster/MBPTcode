"""Space-time GW: ONE self-energy build per evaluation, every MO element from
it (`imaginary_time.counting_sigma_builds`).

WHAT BREAKS IF THIS FAILS. A route that forms the self-energy's matrix
elements one state at a time (a diagonal contracted per state from grid
tiles, pair rows or pair densities) does the work of the whole self-energy
again for every state asked for; the outside curve asks for every orbital,
and the per-state route over ranks was the slowest step of a force at
ACRXTN + 2 mCP. The rule: each tau point's self-energy is built once per
evaluation, on one rank, in one basis, and every element a caller needs is
read from that build.

Water/cc-pVDZ Hartree-Fock (and its cation, unrestricted), every state of
the window, through `solve_qp_energy_space_time`:
  * one rank in core (the AO build), the frequency-blocked route, 2 and 3
    simulated ranks (the grid-tile build), the unrestricted reference over 2
    ranks and the density-fitted factor: every tau point built exactly once
    per evaluation, by one route;
  * over ranks the roots are the same bits at 2 and 3 ranks and every rank's
    is rank 0's; against the one-rank AO build they agree to the
    reproducibility bar of a re-associated sum;
  * the density-fitted route's one build gives the diagonal the per-state
    pair-density formula gives, to a few ulp;
  * no per-state self-energy routine is left in the source.
"""
import pathlib
import warnings

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.utils.grids.time_frequency import (COSINE_TW, COSINE_WT, SINE_TW,
                                                 minimax_transform_weights,
                                                 sigma_fit_ranges)
from src.Base.utils.parallel.mpi_grid import distributed
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.SingleReference.GW import imaginary_time as it
from src.SingleReference.GW.space_time import (separable_factors,
                                               solve_qp_energy_space_time)
from src.gradients.gwbse.qp_factors import DensityFittedFactors
from src.gradients.rpa.df_factorization import df_auxbasis
from src.Base.numerics.numerics import Numerics
from tests.isdf_test_grid import g1
from tests.molecules import WATER
from tests.pins import RECORDING_BLAS, matches
from tests.test_df_space_time import factors_at

ROOT = pathlib.Path(__file__).resolve().parents[1]
#: Ha: the one-rank AO build against the grid-tile build of the same
#: self-energy, a re-associated sum carried through the Pade continuation
#: (measured 6.4e-9 on naphthalene, 0 on water)
REASSOCIATED_ROOT = 1e-7
#: The per-state self-energy routines the one build replaced, and the two
#: slice routines with their adjoints
GONE = ('SigmaPairs', 'self_energy_diagonal_rows', 'self_energy_branch_sums',
        'self_energy_diagonal_tiles', 'self_energy_branch_sums_tiles',
        'self_energy_diagonal_density_fitted', 'selfenergy_block',
        'selfenergy_diag', 'selfenergy_block_backward',
        'selfenergy_diag_backward')


@pytest.fixture(scope='module')
def water():
    warnings.simplefilter('ignore')
    mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='cc-pvdz-ri')
    mf.kernel()
    with distributed(None):
        fac = separable_factors(mf, mol, auxbasis='cc-pvdz-ri', counts=g1(mol))
    return mol, mf, mol.nelectron // 2, fac


def solve(mol, mf, nocc, fac, comm=None, **kw):
    """(roots, Z, builds) of every state; builds the (route, tau) records of
    this evaluation."""
    states = np.arange(mol.nao_nr())
    log = it.counting_sigma_builds()
    try:
        t = {}
        r, z = solve_qp_energy_space_time(mf, mol, nocc, states, factors=fac,
                                          with_z=True, timings=t, **kw)
        return np.asarray(r), np.asarray(z), list(log), t
    finally:
        if comm is None or comm.Get_rank() == 0:
            it.stop_counting_sigma_builds()


def once_each(builds, ntau=None):
    """Every tau point built exactly once, by one route."""
    ks = sorted(k for _, k in builds)
    assert len({r for r, _ in builds}) == 1, builds
    assert ks == sorted(set(ks)), builds
    if ntau is not None:
        assert ks == list(range(ntau)), (ks, ntau)


def test_one_rank_builds_each_tau_point_once(water):
    mol, mf, nocc, fac = water
    with distributed(None):
        r, z, builds, t = solve(mol, mf, nocc, fac)
    once_each(builds)
    assert builds[0][0] == 'ao'


def test_the_frequency_blocked_route_builds_each_tau_point_once(water):
    mol, mf, nocc, fac = water
    with distributed(None):
        r, z, builds, _ = solve(mol, mf, nocc, fac, freq_block=4)
        r1, z1, builds1, _ = solve(mol, mf, nocc, fac)
    once_each(builds)
    assert len(builds) == len(builds1)


def test_ranks_build_each_tau_point_once_and_agree(water):
    mol, mf, nocc, fac = water
    with distributed(None):
        r_one, z_one, one, _ = solve(mol, mf, nocc, fac)
    got = {}
    for size in (2, 3):
        log = it.counting_sigma_builds()
        out = run_simulated(lambda comm: solve_qp_energy_space_time(
            mf, mol, nocc, np.arange(mol.nao_nr()), factors=fac,
            with_z=True), size)
        builds = list(log)
        it.stop_counting_sigma_builds()
        once_each(builds, len(one))
        assert builds[0][0] == 'tiles'
        roots = [np.asarray(o[0]) for o in out]
        assert all(np.array_equal(x, roots[0]) for x in roots), size
        got[size] = roots[0]
        assert np.nanmax(np.abs(roots[0] - r_one)) <= REASSOCIATED_ROOT
    assert np.array_equal(got[2], got[3])


def test_the_unrestricted_route_over_ranks_builds_each_tau_point_once():
    warnings.simplefilter('ignore')
    mol = gto.M(atom=WATER, basis='cc-pvdz', charge=1, spin=1, verbose=0)
    mf = scf.UHF(mol).density_fit(auxbasis='cc-pvdz-ri')
    mf.kernel()
    with distributed(None):
        fac = separable_factors(mf, mol, auxbasis='cc-pvdz-ri', counts=g1(mol))
        ref = solve_qp_energy_space_time(mf, mol, mol.nelec, np.arange(3, 7),
                                         factors=fac)
    log = it.counting_sigma_builds()
    out = run_simulated(lambda comm: solve_qp_energy_space_time(
        mf, mol, mol.nelec, np.arange(3, 7), factors=fac), 2)
    builds = list(log)
    it.stop_counting_sigma_builds()
    once_each(builds)
    assert builds[0][0] == 'tiles'
    assert np.array_equal(np.asarray(out[0]), np.asarray(out[1]))
    assert np.nanmax(np.abs(np.asarray(out[0]) - np.asarray(ref))) <= (
        REASSOCIATED_ROOT)


def per_state_df(B, Wt_tau, eps, nocc, tau_points, omega_out, states, mu):
    """The per-state pair-density diagonal the density-fitted route was
    (Sigma^<_pp = sum_i e^{(e_i - mu) tau} B_p[:,i]^T Wt B_p[:,i] ...): the
    reference of its one build."""
    occ, virt = np.arange(nocc), np.arange(nocc, len(eps))
    rS = sigma_fit_ranges(eps, nocc, mu=mu)[1]
    C = minimax_transform_weights(COSINE_TW, tau_points, omega_out, *rS,
                                  warn=False)[0]
    S = minimax_transform_weights(SINE_TW, tau_points, omega_out, *rS,
                                  warn=False)[0]
    sig_l = np.zeros((len(tau_points), len(states)))
    sig_g = np.zeros_like(sig_l)
    for k, tau in enumerate(tau_points):
        w, u = np.exp((eps[occ] - mu) * tau), np.exp(-(eps[virt] - mu) * tau)
        for s, p in enumerate(states):
            Bp = B[:, int(p), :]
            bYb = np.einsum('Pq,Pq->q', Bp, Wt_tau[k] @ Bp)
            sig_l[k, s] = bYb[occ] @ w
            sig_g[k, s] = -(bYb[virt] @ u)
    return -0.5 * ((sig_g + sig_l).T @ C.T + 1j * ((sig_g - sig_l).T @ S.T))


def test_the_density_fitted_build_is_the_per_state_formula():
    warnings.simplefilter('ignore')
    mol, mf, f = factors_at(WATER)
    nocc = mol.nelectron // 2
    eps = np.asarray(mf.mo_energy, float)
    mu = 0.5 * (eps[nocc - 1] + eps[nocc])
    B = np.asarray(f.B)
    naux = B.shape[0]
    rng = np.random.default_rng(7)
    nfreq, ntau = 6, 5
    W = rng.normal(size=(nfreq, naux, naux)) * 1e-2
    W = W + W.transpose(0, 2, 1)
    tau = np.linspace(0.2, 4.0, ntau)
    omega_in = np.linspace(0.1, 3.0, nfreq)
    omega_out = np.linspace(0.05, 2.0, 4)
    states = np.arange(len(eps))
    log = it.counting_sigma_builds()
    got = it.self_energy_density_fitted(B, W, eps, nocc, tau, omega_in,
                                        omega_out, states, mu=mu)
    builds = list(log)
    it.stop_counting_sigma_builds()
    assert builds == [('df', k) for k in range(ntau)]
    rW = sigma_fit_ranges(eps, nocc, mu=mu)[0]
    Ctw = minimax_transform_weights(COSINE_WT, tau, omega_in, *rW,
                                    warn=False)[0]
    want = per_state_df(B, it._transform_screened(Ctw, W), eps, nocc, tau,
                        omega_out, states, mu)
    for part in (np.real, np.imag):
        assert matches(part(got), part(want), RECORDING_BLAS, quantity='root')


def test_no_per_state_self_energy_routine_is_left():
    hits = []
    for path in (ROOT / 'src').rglob('*.py'):
        text = path.read_text()
        for name in GONE:
            if f'def {name}(' in text or f'class {name}' in text:
                hits.append((str(path.relative_to(ROOT)), name))
    assert not hits, hits
