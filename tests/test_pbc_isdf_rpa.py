"""THC-RPA with k-point sampling.

The validation here is deliberately a ladder of three, because only the last
rung needs an external oracle and the first two are exact:

  1. the k -> R FFT against the direct k-sum. Same quantity, no grid, no
     approximation -- so this must hold at machine precision. It is the only
     genuinely new algorithmic step on the consumer side, and the one place a
     momentum-mesh indexing error could hide;
  2. the imaginary-time route against Pi built from its definition. Isolates
     the tau grid and the cosine transform from everything else;
  3. E_c against `pbc_rpa.ri_rpa_ecorr`, which is the physics.

All three run here. Rung 3 compares against a stored RI-V value rather than
recomputing it, because that reference costs hours on this mesh while the
whole THC route costs seconds -- see RI_V_ECORR below.
"""
import json
import os
import sys
import threading
import time
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf.pbc import dft, gto, scf, tools
from pyscf.pbc.scf import addons
from scipy.special import expit

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.Base.numerical_flags import collecting
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.Base.utils.grids.matsubara import IRBasis, beta_from_mf
from src.Base.utils.grids.time_frequency import TimeFrequencyGrid
from src.SingleReference.LinearResponse.space_time import NonPositiveDielectric
from src.SingleReference.Periodic import pbc_isdf
from src.SingleReference.Periodic import pbc_isdf_gw as thcgw
from src.SingleReference.Periodic import pbc_isdf_rpa as thcrpa
from src.SingleReference.Periodic.pbc_integrals import get_momentum_transfer_map
from src.SingleReference.Periodic.pbc_isdf import build_isdf_kpts
from src.SingleReference.Periodic.pbc_smallq import make_coulG_constant_head
from src.SingleReference.Periodic.pbc_occupations import (fermi_level_from_mf,
                                                          transition_window)

KMESH = [2, 2, 1]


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
def thc():
    cell = _diamond()
    kpts = cell.make_kpts(KMESH)
    mf = scf.KRHF(cell, kpts=kpts).density_fit()
    mf.kernel()
    assert mf.converged
    mo = [np.asarray(c) for c in mf.mo_coeff]
    mo_energy = np.asarray(mf.mo_energy)
    mo_occ = np.asarray(mf.mo_occ)
    nocc = int((np.asarray(mf.mo_occ)[0] > 1e-8).sum())
    nmo = mo[0].shape[1]
    kplus = get_momentum_transfer_map(cell, kpts)
    X, V, info = build_isdf_kpts(cell, mo, kpts, 8 * nmo)
    return cell, kpts, mo, mo_energy, mo_occ, nocc, kplus, X, V


def test_kspace_fft_matches_direct_ksum(thc):
    """Rung 1. The correlation sum_k Go^k * Gv^{k+q} done as an FFT over the
    mesh is the SAME number, not an approximation of it, so anything above
    machine precision is a mesh-indexing bug.
    """
    cell, kpts, mo, mo_energy, mo_occ, nocc, kplus, X, V = thc
    mu = thcrpa.chemical_potential(mo_energy, mo_occ)
    worst = 0.0
    for tau in (0.05, 0.5, 2.0):
        Go, Gv = thcrpa.green_functions_tau(X, mo_energy, mo_occ, tau, mu)
        fft = thcrpa.polarizability_tau_all_q_fft(Go, Gv, KMESH)
        for q in range(len(kpts)):
            direct = thcrpa.polarizability_tau(Go, Gv, kplus, q)
            worst = max(worst, abs(fft[q] - direct).max() / abs(direct).max())
    assert worst < 1e-12, f"FFT vs direct k-sum: {worst:.3e}"


def test_fft_route_rejects_a_mismatched_mesh(thc):
    """The FFT route silently gives nonsense if handed k-points that are not
    the full regular mesh in make_kpts order, so it refuses instead."""
    cell, kpts, mo, mo_energy, mo_occ, nocc, kplus, X, V = thc
    mu = thcrpa.chemical_potential(mo_energy, mo_occ)
    Go, Gv = thcrpa.green_functions_tau(X, mo_energy, mo_occ, 0.5, mu)
    with pytest.raises(ValueError, match='regular mesh'):
        thcrpa.polarizability_tau_all_q_fft(Go, Gv, [2, 2, 2])


def test_imaginary_time_route_matches_the_definition(thc):
    """Rung 2. Pi from Go * Gv plus a cosine transform, against Pi built term
    by term in frequency. Isolates the tau grid from the factorization."""
    cell, kpts, mo, mo_energy, mo_occ, nocc, kplus, X, V = thc
    e_min = mo_energy[:, nocc:].min() - mo_energy[:, :nocc].max()
    e_max = mo_energy[:, nocc:].max() - mo_energy[:, :nocc].min()
    grid = TimeFrequencyGrid.minimax(18, e_min, e_max)
    Pi_t = thcrpa.polarizability_all_q_imaginary_time(X, mo_energy, mo_occ, grid,
                                                      KMESH)
    worst = 0.0
    for q in range(len(kpts)):
        Pi_f = thcrpa.polarizability_q_frequency(X, mo_energy, mo_occ, kplus, q,
                                                 grid.omega_points)
        worst = max(worst, abs(Pi_t[q] - Pi_f).max() / abs(Pi_f).max())
    assert worst < 1e-7, f"tau route vs definition: {worst:.3e}"


def test_polarizability_is_hermitian(thc):
    """Pi is Hermitian in the interpolation index -- which is exactly why a
    misplaced conjugate in its construction would NOT show up here, and why
    the E_c comparison is the real check on that."""
    cell, kpts, mo, mo_energy, mo_occ, nocc, kplus, X, V = thc
    freqs = np.array([0.1, 1.0])
    for q in range(len(kpts)):
        Pi = thcrpa.polarizability_q_frequency(X, mo_energy, mo_occ, kplus, q, freqs)
        for P in Pi:
            assert abs(P - P.conj().T).max() < 1e-10 * abs(P).max()


def test_polarizability_is_negative_semidefinite(thc):
    """chi0 on the imaginary axis has non-positive eigenvalues. A sign error
    anywhere in the transform chain flips this, and unlike Hermiticity it is
    not automatic."""
    cell, kpts, mo, mo_energy, mo_occ, nocc, kplus, X, V = thc
    for q in range(len(kpts)):
        Pi = thcrpa.polarizability_q_frequency(X, mo_energy, mo_occ, kplus, q,
                                               np.array([0.5]))
        w = np.linalg.eigvalsh(Pi[0])
        assert w.max() < 1e-10 * max(1.0, abs(w).max())


def test_a_nonpositive_determinant_is_warned_and_flagged():
    """det(1 - V Pi) <= 0 is a numerical outcome (a broken Pi), not an input:
    the block energy is still returned, from log|det|, with a RuntimeWarning
    and the (q, w) recorded under flags['nonpositive_det'] (a
    numerical event warns and is flagged, it never raises). Synthetic, so no SCF is needed:
    V = 1 and Pi = diag(2, -1) give 1 - V Pi = diag(-1, 2)."""
    Vq = np.eye(2)
    Pi = np.array([np.diag([-0.5, -1.0]), np.diag([2.0, -1.0])])
    flags = {}
    with pytest.warns(RuntimeWarning, match='not positive'):
        acc = thcrpa.ecorr_q_from_pi(Pi, Vq, np.array([1.0, 1.0]), q=3,
                                     flags=flags)
    assert flags == {'nonpositive_det': [(3, 1)]}
    expected = (np.log(1.5 * 2.0) - 1.5 + np.log(2.0) + 1.0) / (2.0 * np.pi)
    assert abs(acc - expected) < 1e-14


#: `pbc_rpa.ri_rpa_ecorr(mf, nw=32)` on the KMESH fixture above, with the default fitting basis
#: (-0.11677862 with 'weigend', 2.2e-5 lower). Pinned
#: rather than recomputed: the RI-V reference rebuilds ft_aopair over the full
#: 47^3 G-grid for every k-pair, orders of magnitude slower than the whole THC
#: route including the factorization.
RI_V_ECORR = -0.11675672


def test_ecorr_matches_ri_v(thc):
    """Rung 3, the physics. THC-RPA against RI-V dRPA on the same mean field.

    Held to 1e-4 Ha. Note this is ~25x TIGHTER than the ~2.6e-3 GDF-vs-FFTDF
    ERI discrepancy of test_pbc_isdf_gamma.py would suggest, and deliberately so: that bar
    bounds comparisons of ERIs, not of energies. E_c contracts the ERI error
    against a smooth response function and the bulk of it cancels, so the
    measured agreement at alpha >= 8 is 1e-5 Ha or better. Setting the bar at
    2e-3 here would have made this test unable to fail.
    """
    cell, kpts, mo, mo_energy, mo_occ, nocc, kplus, X, V = thc
    from src.SingleReference.Periodic.pbc_rpa import build_freq_grid
    freqs, wts = build_freq_grid(mo_energy, nocc, 32)
    Pi = [thcrpa.polarizability_q_frequency(X, mo_energy, mo_occ, kplus, q, freqs)
          for q in range(len(kpts))]
    e_c, per_q = thcrpa.rpa_ecorr_from_pi(Pi, V, wts)
    assert abs(e_c - RI_V_ECORR) < 1e-4, f"E_c(THC) {e_c:.8f} vs {RI_V_ECORR}"


def test_cubic_time_route_matches_quartic_frequency_route():
    """Rung 3b. The CUBIC route reaches the same E_c as the quartic one.

    The imaginary-time route is the whole point of the space-time formulation
    -- O(N_mu^2) per tau against O(N_mu^2 n_occ n_virt) per omega -- and rung
    2 compares Pi alone while rung 3 above runs the frequency route, so without
    this the cubic path could be wrong in any way that survives a Pi comparison
    and no test would say so. It also pins that `route='time'` derives its
    mesh from mf.kpts.

    Driven through the public entry point on purpose, so the driver's own grid
    and mesh plumbing is under test and not just the kernels.
    """
    cell = _diamond()
    kpts = cell.make_kpts(KMESH)
    mf = scf.KRHF(cell, kpts=kpts).density_fit()
    mf.kernel()
    assert mf.converged
    npts = 12 * np.asarray(mf.mo_coeff).shape[-1]

    e_freq, _ = thcrpa.rpa_ecorr_thc(cell, mf, npts, nw=32, route='frequency')
    e_time, _ = thcrpa.rpa_ecorr_thc(cell, mf, npts, route='time', ntau=18)

    # The two routes are the same integral on two different quadratures, so
    # they agree far better than either agrees with RI-V: measured 2.4e-11.
    assert abs(e_freq - e_time) < 1e-8, (e_freq, e_time)
    assert abs(e_time - RI_V_ECORR) < 1e-4, f"E_c(time) {e_time:.8f}"

    # at a temperature far below the gap the Matsubara sum is that integral
    e_beta, diag = thcrpa.rpa_ecorr_thc(cell, mf, npts, route='time', beta=100.0)
    print(f'E_c at beta = 100 minus T = 0: {e_beta - e_freq:.2e}')
    assert abs(e_beta - e_freq) < 1e-7, (e_freq, e_beta)
    assert diag['fit_residual'] < 1e-7


def test_time_route_refuses_a_mismatched_kmesh():
    """A kmesh that disagrees with mf.kpts must raise, not silently reorder.

    The time route FFTs over the mesh, so a wrong-but-plausible mesh permutes
    the transform instead of failing -- the same class of silent error as the
    correlation/convolution swap in test_pbc_isdf_kindex.py.
    """
    cell = _diamond()
    mf = scf.KRHF(cell, kpts=cell.make_kpts(KMESH)).density_fit()
    mf.kernel()
    npts = 4 * np.asarray(mf.mo_coeff).shape[-1]
    with pytest.raises(ValueError, match='does not match'):
        thcrpa.rpa_ecorr_thc(cell, mf, npts, kmesh=[2, 2, 2], route='time',
                             ntau=18)


def _reordered(cell, mf, kpts, order):
    """The mean field `mf` with its k-points listed as `kpts`, point i being its point
    order[i] up to a reciprocal vector: the orbitals are the same functions."""
    move = (cell.get_scaled_kpts(kpts) - cell.get_scaled_kpts(np.asarray(mf.kpts))[order])
    assert abs(move - np.round(move)).max() < 1e-10
    return SimpleNamespace(cell=cell, kpts=kpts, sigma=None,
                           **{name: np.asarray(getattr(mf, name))[order]
                              for name in ('mo_coeff', 'mo_energy', 'mo_occ')})


def _no_symmetry():
    """Atoms at general positions, so that no two grid points tie in the pivot choice."""
    return gto.M(atom='H 0.1 0.2 0.3; H 0.2 0.35 1.05; He 1.7 1.4 2.1', a=np.eye(3) * 3.2,
                 basis='gth-szv', pseudo='gth-pade', mesh=[15, 15, 15], verbose=0)


def test_energy_does_not_depend_on_the_first_k_point():
    """-1/3, 0, 1/3 is the Gamma mesh 0, 1/3, 2/3 listed from another point. The
    transfers are the same, and so is every number, on each route."""
    cell = _no_symmetry()
    mf = scf.KRHF(cell, cell.make_kpts([3, 1, 1]), exxdiv=None).density_fit()
    mf.kernel()
    moved = _reordered(cell, mf, cell.make_kpts([3, 1, 1], with_gamma_point=False), [2, 0, 1])
    for route in ('frequency', 'time'):
        ref, _ = thcrpa.rpa_ecorr_thc(cell, mf, alpha=8, nw=16, route=route)
        e_c, _ = thcrpa.rpa_ecorr_thc(cell, moved, alpha=8, nw=16, route=route)
        print(f'{route}: from -1/3 {e_c:.10f}, from Gamma {ref:.10f}')
        assert abs(e_c - ref) < 1e-6 * abs(ref)
    ref = thcrpa.rpa_ecorr_thc_streaming(cell, mf, alpha=8, nw=16)
    assert abs(thcrpa.rpa_ecorr_thc_streaming(cell, moved, alpha=8, nw=16) - ref) < 1e-6 * abs(ref)


def test_k_points_in_another_order():
    """The time routes transform over the list and refuse it; the frequency route
    follows the index maps and gives the same energy."""
    cell = _no_symmetry()
    mf = scf.KRHF(cell, cell.make_kpts([4, 1, 1]), exxdiv=None).density_fit()
    mf.kernel()
    order = [0, 2, 1, 3]
    shuffled = _reordered(cell, mf, np.asarray(mf.kpts)[order], order)
    with pytest.raises(ValueError, match='order of cell.make_kpts'):
        thcrpa.rpa_ecorr_thc(cell, shuffled, alpha=8, route='time')
    with pytest.raises(ValueError, match='order of cell.make_kpts'):
        thcgw.qp_energy_thc(cell, shuffled, alpha=8)
    ref, _ = thcrpa.rpa_ecorr_thc(cell, mf, alpha=8, nw=16)
    e_c, _ = thcrpa.rpa_ecorr_thc(cell, shuffled, alpha=8, nw=16)
    assert abs(e_c - ref) < 1e-6 * abs(ref)


def test_a_mesh_without_the_inverse_points_is_refused():
    cell = _no_symmetry()
    kpts = cell.make_kpts([3, 1, 1], scaled_center=[0.1, 0.0, 0.0])
    nmo = cell.nao_nr()
    twisted = SimpleNamespace(cell=cell, kpts=kpts, mo_coeff=np.tile(np.eye(nmo), (3, 1, 1)),
                              mo_energy=np.tile(np.arange(nmo, dtype=float), (3, 1)),
                              mo_occ=np.tile([2.0, 2.0, 0.0], (3, 1)))
    for run in (lambda: thcrpa.rpa_ecorr_thc(cell, twisted, alpha=8, route='frequency'),
                lambda: thcrpa.rpa_ecorr_thc(cell, twisted, alpha=8, route='time'),
                lambda: thcrpa.rpa_ecorr_thc_streaming(cell, twisted, alpha=8),
                lambda: thcgw.qp_energy_thc(cell, twisted, alpha=8)):
        with pytest.raises(ValueError, match='-k for every k'):
            run()


def test_streaming_route_is_bit_identical_to_the_all_q_route():
    """The q-outer, omega-blocked loop must be the SAME number.

    It exists for memory, not accuracy, so any deviation is a defect rather
    than a trade-off. Measured: exactly 0 at one block, and 1.4e-17 (one ULP,
    from summation order) at every smaller block size.

    What it avoids: V for every q and Pi for every (q, omega) -- but note the
    binding term is neither of those: it is the (N_mu x N_r) zeta
    intermediates.
    """
    cell = _diamond()
    mf = scf.KRHF(cell, kpts=cell.make_kpts(KMESH)).density_fit()
    mf.kernel()
    assert mf.converged
    ref, _ = thcrpa.rpa_ecorr_thc(cell, mf, alpha=8, nw=32)
    for blk in (None, 8, 1):
        e = thcrpa.rpa_ecorr_thc_streaming(cell, mf, alpha=8, nw=32,
                                           freq_block=blk)
        assert abs(e - ref) < 1e-15, (blk, e, ref)


def test_q_subsets_reduce_to_the_whole():
    """Each transfer contributes one scalar and nothing couples them.

    This is the parallel decomposition: a rank owns a `q_list`, and the
    reduction is a plain sum. Asserted here so the distributed route inherits
    a checked property rather than an assumed one.
    """
    cell = _diamond()
    mf = scf.KRHF(cell, kpts=cell.make_kpts(KMESH)).density_fit()
    mf.kernel()
    ref, _ = thcrpa.rpa_ecorr_thc(cell, mf, alpha=8, nw=16)
    nq = len(mf.kpts)
    acc = {}
    for qs in ([0, 1], [2, 3]):
        _, per_q = thcrpa.rpa_ecorr_thc_streaming(cell, mf, alpha=8, nw=16,
                                                  q_list=qs, return_per_q=True)
        acc.update(per_q)
    assert sorted(acc) == list(range(nq))
    assert abs(sum(acc.values()) / nq - ref) < 1e-15


def test_checkpoints_shard_merge_and_resume(tmp_path):
    """The job-array pattern: shards write, a merge reads, exactly.

    Each transfer's E_c is one scalar, so an array task can own a `q_list`,
    write per-q files, and a merge job sum them. Verified here in one process
    because the mechanism, not the scheduler, is what can be wrong.

    Resume must also SKIP the factorization when everything is cached -- the
    build is the expensive half, so a resume that rebuilds it has not resumed.
    """
    cell = _diamond()
    mf = scf.KRHF(cell, kpts=cell.make_kpts(KMESH)).density_fit()
    mf.kernel()
    ck = str(tmp_path / 'ck')
    ref, _ = thcrpa.rpa_ecorr_thc(cell, mf, alpha=8, nw=16)

    for shard in ([0, 1], [2, 3]):
        thcrpa.rpa_ecorr_thc_streaming(cell, mf, alpha=8, nw=16, q_list=shard,
                                       checkpoint_dir=ck)
    assert sorted(os.listdir(ck)) == [f'ec_q{q:04d}.json' for q in range(4)]

    merged = thcrpa.rpa_ecorr_thc_streaming(cell, mf, alpha=8, nw=16,
                                            checkpoint_dir=ck)
    assert abs(merged - ref) < 1e-15, (merged, ref)

    t0 = time.time()
    again = thcrpa.rpa_ecorr_thc_streaming(cell, mf, alpha=8, nw=16,
                                           checkpoint_dir=ck)
    assert abs(again - ref) < 1e-15
    assert time.time() - t0 < 1.0, 'a fully cached resume rebuilt something'


def test_flags_come_back_with_the_files_of_their_transfers(tmp_path, monkeypatch):
    """A kernel of the wrong sign, its own check switched off, on two k-points without Gamma and with too few points: the
    determinant is negative and the points are incomplete. A run that reads every file, one that merges two tasks and one that
    makes one of the transfers itself say what the whole run says. A file without the entries, as they were written before, is read."""
    cell = _no_symmetry()
    mf = scf.KRHF(cell, cell.make_kpts([2, 1, 1], with_gamma_point=False), exxdiv=None).density_fit()
    mf.kernel()
    monkeypatch.setattr(pbc_isdf, 'assert_kernel_admissible', lambda *args, **kwargs: None)

    def run(name, **kw):
        flags, raised = {}, []
        with collecting(raised), warnings.catch_warnings(record=True) as warned:
            warnings.simplefilter('always')
            e_c = thcrpa.rpa_ecorr_thc_streaming(cell, mf, alpha=3, nw=8, coulG_fn=_bare(-40.0), flags=flags,
                                                 checkpoint_dir=name and str(tmp_path / name), **kw)
        said = {(entry['flag'], entry['message']) for entry in raised}
        assert len(raised) == len(said)
        return e_c, sorted(flags.get('nonpositive_det', [])), said, {w.category for w in warned if str(w.message) in {m for _, m in said}}

    whole = run(None)
    assert whole[1] and {name for name, _ in whole[2]} == {'nonpositive_det', 'pbc_isdf_points_incomplete'}
    assert whole[3] == {NonPositiveDielectric, pbc_isdf.InterpolationIncomplete}
    assert run('one') == whole and run('one') == whole
    for q in (0, 1):
        run('tasks', q_list=[q])
    assert run('tasks') == whole
    os.remove(tmp_path / 'tasks' / 'ec_q0001.json')
    assert run('tasks') == whole
    for q in (0, 1):
        path = tmp_path / 'one' / f'ec_q{q:04d}.json'
        rec = json.loads(path.read_text())
        path.write_text(json.dumps({key: rec[key] for key in ('q', 'ec_q', 'signature')}))
    assert run('one') == (whole[0], [], set(), set())


def test_a_stale_checkpoint_is_refused(tmp_path):
    """Reusing a checkpoint from other parameters would MIX two calculations.

    The result would look converged and be a blend, which no downstream check
    could detect -- so the signature covers the rank, the frequency grid, the
    mesh, the k-points and the mean field, and a mismatch raises.
    """
    cell = _diamond()
    mf = scf.KRHF(cell, kpts=cell.make_kpts(KMESH)).density_fit()
    mf.kernel()
    ck = str(tmp_path / 'ck')
    thcrpa.rpa_ecorr_thc_streaming(cell, mf, alpha=8, nw=16, checkpoint_dir=ck)
    for changed in ({'alpha': 12, 'nw': 16}, {'alpha': 8, 'nw': 24}):
        with pytest.raises(ValueError, match='DIFFERENT calculation'):
            thcrpa.rpa_ecorr_thc_streaming(cell, mf, checkpoint_dir=ck,
                                           **changed)


def _bare(factor):
    return lambda c, q, G: factor * tools.get_coulG(c, k=q, mesh=c.mesh, Gv=G)


@pytest.mark.parametrize('first, other', [
    (dict(coulG_fn=_bare(1.0)), dict(coulG_fn=_bare(0.5))),
    (dict(coulG_fn=make_coulG_constant_head(_bare(1.0), 0.3)),
     dict(coulG_fn=make_coulG_constant_head(_bare(1.0), 0.4))),
    ({}, dict(threshold=1e-2)),
    ({}, 'rotated orbitals')], ids=['kernel', 'head', 'threshold', 'orbitals'])
def test_a_checkpoint_of_another_run_is_refused(tmp_path, first, other):
    """None of these changes the frequency grid or the levels: two kernels of one name,
    two reference momenta of the constant head, another occupation threshold, other
    orbitals at the same energies. The run that wrote the file still resumes."""
    cell = _no_symmetry()
    mf = scf.KRHF(cell, cell.make_kpts([2, 1, 1]), exxdiv=None).density_fit()
    mf.kernel()

    def run(mf=mf, **kw):
        return thcrpa.rpa_ecorr_thc_streaming(cell, mf, alpha=6, nw=8,
                                              checkpoint_dir=str(tmp_path), **kw)

    e_c = run(**first)
    assert run(**first) == e_c
    if other == 'rotated orbitals':
        turn = np.array([[0.6, 0.8, 0.0], [-0.8, 0.6, 0.0], [0.0, 0.0, 1.0]])
        other = dict(mf=SimpleNamespace(
            cell=cell, kpts=mf.kpts, sigma=None, mo_energy=mf.mo_energy, mo_occ=mf.mo_occ,
            mo_coeff=np.asarray(mf.mo_coeff) @ turn))
    with pytest.raises(ValueError, match='DIFFERENT calculation'):
        run(**other)


@pytest.mark.parametrize('with_gamma', [True, False])
def test_a_checkpoint_on_other_points_is_refused(tmp_path, monkeypatch, with_gamma):
    """A file written when the points of every mesh were those of zero transfer: a mesh without
    Gamma has others now, and one with Gamma goes on from its file."""
    cell = _no_symmetry()
    mf = scf.KRHF(cell, cell.make_kpts([2, 1, 1], with_gamma_point=with_gamma), exxdiv=None).density_fit()
    mf.kernel()

    def run(**kw):
        return thcrpa.rpa_ecorr_thc_streaming(cell, mf, alpha=6, nw=8, checkpoint_dir=str(tmp_path), **kw)

    with monkeypatch.context() as before:
        for module in (pbc_isdf, thcrpa):
            before.setattr(module, 'has_own_inverse', lambda cell, kpts: True)
        run(q_list=[0])
    if with_gamma:
        assert run() == pytest.approx(thcrpa.rpa_ecorr_thc_streaming(cell, mf, alpha=6, nw=8), abs=1e-12)
    else:
        with pytest.raises(ValueError, match='DIFFERENT calculation'):
            run()


def test_checkpoint_write_survives_a_shared_path(tmp_path):
    """The per-q checkpoint is a `write_json_atomic` call site of its own, and
    a job array runs one q per task, one task per machine, onto one shared
    checkpoint directory -- so it is exposed to a temporary-name collision
    between writers.

    A large signature forces `json.dump` into several writes, so a temporary
    name shared between writers would have something to tear.
    """
    checkpoint_dir = str(tmp_path)
    signatures = ['a' * 200_000 + str(r) for r in range(2)]
    barrier = threading.Barrier(2)

    def one_rank(comm):
        r = comm.Get_rank()
        seen = []
        for _ in range(20):
            barrier.wait(timeout=60)
            thcrpa._write_checkpoint(checkpoint_dir, 0, float(r), signatures[r])
            seen.append(thcrpa._read_checkpoint(checkpoint_dir, 0))
        return seen

    for seen in run_simulated(one_rank, 2):
        assert len(seen) == 20
        for got in seen:
            assert got['signature'] in signatures  # whole, and one writer's own
    got = thcrpa._read_checkpoint(checkpoint_dir, 0)
    assert got['signature'] in signatures
    # a private name is only unique while it exists, so it has to be cleaned up
    assert not [p for p in os.listdir(tmp_path) if p.endswith('.tmp')]


def test_ecorr_improves_with_rank(thc):
    """alpha = 4 must be visibly worse than the alpha = 8 fixture.

    Guards against the E_c agreement being insensitive to the factorization
    -- if a bug made V or Pi independent of the rank, the rung-3 test alone
    would still pass.
    """
    cell, kpts, mo, mo_energy, mo_occ, nocc, kplus, X, V = thc
    from src.SingleReference.Periodic.pbc_rpa import build_freq_grid
    freqs, wts = build_freq_grid(mo_energy, nocc, 32)
    X4, V4, _ = build_isdf_kpts(cell, mo, kpts, 4 * mo[0].shape[1])
    Pi4 = [thcrpa.polarizability_q_frequency(X4, mo_energy, mo_occ, kplus, q, freqs)
           for q in range(len(kpts))]
    e4, _ = thcrpa.rpa_ecorr_from_pi(Pi4, V4, wts)
    assert abs(e4 - RI_V_ECORR) > 1e-3


def test_metallic_occupations_are_refused():
    """The metallic case must fail LOUDLY, because it cannot fail visibly.

    The T = 0 route sizes its grid with one integer nocc at every k-point.
    That is exact for a gap and wrong for a metal, and the wrongness
    is a continuity failure across a parameter -- an equation of state jumping
    when a per-k occupied count steps -- not a pointwise one. No test in this
    file, including all of the ones above, would notice it, because at any
    single fixed geometry the integer split is perfectly self-consistent.
    Hence a guard rather than a warning.

    Both real failure modes are covered: genuinely fractional occupations
    (Fermi smearing), and integer occupations whose COUNT differs per k-point
    -- measured [3, 4, 4, 6, 4, 6, 6, 8] for bulk BCC Li at 2x2x2.

    NOTE this guard protects only the T = 0 imaginary-time route. The
    frequency route and the beta/IR time route are occupation-weighted and
    handle metals directly.
    """
    from src.SingleReference.Periodic.pbc_isdf_rpa import require_integer_occupation

    gapped = np.array([[2., 2., 0., 0.], [2., 2., 0., 0.]])
    assert require_integer_occupation(gapped) == 2

    smeared = np.array([[2., 1.3, 0.7, 0.], [2., 1.9, 0.1, 0.]])
    with pytest.raises(NotImplementedError, match='fractional occupations'):
        require_integer_occupation(smeared)

    ragged = np.array([[2., 2., 0., 0.], [2., 2., 2., 0.]])
    with pytest.raises(NotImplementedError, match='varies across k-points'):
        require_integer_occupation(ragged)


# --- occupation-weighted response ------------------------------------------

def _pi_ov(X, mo_energy, nocc, kplus, q, freqs):
    """Pi^q(i.omega) of a gap by the occupied-virtual definition,
    (2/Nk) sum_k sum_ia conj(B_ia) chi_ia B_ia^T with chi_ia = 2 e_ia/(w^2 + e_ia^2)."""
    nkpts, npts = len(X), X[0].shape[0]
    e = np.asarray(mo_energy)
    Pi = np.zeros((len(freqs), npts, npts), dtype=np.complex128)
    for k in range(nkpts):
        kq = kplus[q, k]
        B = np.einsum('mi,ma->mia', X[k][:, :nocc].conj(), X[kq][:, nocc:],
                      optimize=True).reshape(npts, -1)
        eia = (e[k][:nocc, None] - e[kq][None, nocc:]).ravel()
        for w, omega in enumerate(freqs):
            Pi[w] += (2.0 / nkpts) * (B.conj() * (2.0 * eia / (omega ** 2 + eia ** 2))) @ B.T
    return Pi


def test_weighted_response_is_the_occupied_virtual_one_on_a_gap(thc):
    """THE GATE. A gapped system is the T -> 0 limit of the weighted
    expression, so it must equal the occupied-virtual definition to machine
    precision -- not to a tolerance.

    This is what fixes the CONSTANTS, and it is precisely what a continuity
    test cannot see: folding sqrt(f_m - f_n) into the pair factor moves a
    factor of 2 out of the prefactor (that 2 was never a spin factor, it is
    f_m - f_n = 2 - 0 for a restricted gapped calculation), and only an exact
    reduction pins that.
    """
    cell, kpts, mo, mo_energy, mo_occ, nocc, kplus, X, V = thc
    from src.SingleReference.Periodic.pbc_rpa import build_freq_grid
    freqs, wts = build_freq_grid(mo_energy, nocc, 32)

    worst = 0.0
    for q in range(len(kpts)):
        Pi_i = _pi_ov(X, mo_energy, nocc, kplus, q, freqs)
        Pi_w = thcrpa.polarizability_q_frequency(X, mo_energy, mo_occ,
                                                 kplus, q, freqs)
        worst = max(worst, abs(Pi_i - Pi_w).max() / abs(Pi_i).max())
    assert worst < 1e-13, f"weighted vs occupied-virtual Pi: {worst:.3e}"


def test_weighted_tau_route_matches_weighted_frequency(thc):
    """The cubic weighted route against the quartic weighted one, on a bosonic
    IR grid. beta = 100 is the physically relevant scale (a metal at Fermi
    sigma = 0.01 Ha IS beta = 100)."""
    cell, kpts, mo, mo_energy, mo_occ, nocc, kplus, X, V = thc
    _, e_max = transition_window(mo_energy, mo_occ)
    grid = TimeFrequencyGrid.ir(100.0, 1.5 * e_max, statistics='boson')
    Pi_t = thcrpa.polarizability_all_q_imaginary_time(X, mo_energy, mo_occ,
                                                          grid, KMESH)
    worst = 0.0
    for q in range(len(kpts)):
        Pi_f = thcrpa.polarizability_q_frequency(X, mo_energy, mo_occ,
                                                     kplus, q, grid.omega_points)
        worst = max(worst, abs(Pi_t[q] - Pi_f).max() / abs(Pi_f).max())
    assert worst < 1e-7, f"weighted tau vs weighted frequency: {worst:.3e}"


def test_weighted_tau_refuses_a_t0_grid_for_fractional_occupations(thc):
    """A T = 0 half-line grid is wrong for a metal for three independent
    reasons -- unbounded summand past tau = beta, wrong weight without the
    finite-interval (1 - e^{-beta Delta}) factor, and the two fail separately.
    So it is refused rather than silently used; integer occupations take it
    (rung 2)."""
    cell, kpts, mo, mo_energy, mo_occ, nocc, kplus, X, V = thc
    smeared = np.array(mo_occ, dtype=float)
    smeared[:, nocc - 1], smeared[:, nocc] = 1.5, 0.5
    minimax = TimeFrequencyGrid.minimax(18, *transition_window(mo_energy, mo_occ))
    with pytest.raises(ValueError, match='bosonic IR grid'):
        thcrpa.polarizability_all_q_imaginary_time(X, mo_energy, smeared,
                                                   minimax, KMESH)


def test_green_functions_do_not_overflow_at_large_beta(thc):
    """f_m e^{(eps_m - mu) tau} is bounded only because the factors cancel.
    Formed naively it is 0 * inf = NaN at any beta large enough to matter
    (measured: NaN at beta = 100 on this system), so it is formed in logs."""
    cell, kpts, mo, mo_energy, mo_occ, nocc, kplus, X, V = thc
    mu = thcrpa.chemical_potential(mo_energy, mo_occ)
    for tau in (1.0, 100.0, 1000.0):
        Go, Gv = thcrpa.green_functions_tau(X, mo_energy, mo_occ, tau, mu)
        assert np.isfinite(Go).all(), f"Go not finite at tau={tau}"
        assert np.isfinite(Gv).all(), f"Gv not finite at tau={tau}"


# --- finite temperature ------------------------------------------------------

def _pi_all_pairs(X, mo_energy, mo_occ, kplus, q, freqs, beta):
    """Pi^q(i.nu) from the Lindhard sum over ALL ordered pairs of orbitals,
    -(1/Nk) sum (f_m - f_n) D / (nu^2 + D^2) with D = e_n - e_m, where a pair
    of equal energy has the limit beta f (2 - f) / 2 of (f_m - f_n) / D at nu = 0."""
    Pi = np.zeros((len(freqs),) + (X[0].shape[0],) * 2, dtype=complex)
    for k in range(len(X)):
        kq = kplus[q, k]
        fm = np.asarray(mo_occ[k])[:, None]
        w = fm - np.asarray(mo_occ[kq])[None, :]
        D = np.asarray(mo_energy[kq])[None, :] - np.asarray(mo_energy[k])[:, None]
        same = abs(D) < 1e-7
        static = np.where(same, 0.5 * beta * fm * (2.0 - fm),
                          w / np.where(same, 1.0, D)).ravel()
        B = np.einsum('pm,pn->pmn', X[k].conj(), X[kq]).reshape(len(X[k]), -1)
        for i, nu in enumerate(freqs):
            chi = static if nu == 0 else (w * D / (nu ** 2 + D ** 2)).ravel()
            Pi[i] -= (B.conj() * chi) @ B.T / len(X)
    return Pi


def _matsubara_sum(pi_of_q, V, beta, nmax):
    """(1/Nq) sum_q (1/beta) [F(0)/2 + sum_{n>0} F(nu_n)] term by term up to
    nmax, the rest from the nu^-4 decay of F."""
    nu = 2.0 * np.pi * np.arange(nmax + 1) / beta
    total = 0.0
    for q, Vq in enumerate(V):
        VP = Vq @ pi_of_q(q, nu)
        F = (np.linalg.slogdet(np.eye(len(Vq)) - VP)[1]
             + np.trace(VP, axis1=1, axis2=2).real)
        total += (0.5 * F[0] + F[1:].sum()) / beta + F[-1] * nu[-1] / (6.0 * np.pi)
    return total / len(V)


def _small_gap(coupling=1.0):
    """Two k-points, three levels each, the smallest transition 0.01 Ha at
    beta = 100, with the Fermi occupations of that temperature. No SCF: real
    random orbital values and a random positive interaction."""
    rng = np.random.default_rng(0)
    e = np.array([[-0.50, -0.01, 0.40], [-0.45, 0.00, 0.50]])
    X = [rng.normal(size=(4, 3)) for _ in range(2)]
    A = rng.normal(size=(2, 4, 4))
    beta, mu = 100.0, -0.005
    return SimpleNamespace(
        X=X, e=e, beta=beta, mu=mu, occ=2.0 * expit(-beta * (e - mu)),
        V=[coupling * a @ a.T for a in A], kmesh=[2, 1, 1],
        kplus=np.array([[0, 1], [1, 0]]))


def test_a_gap_of_the_size_of_the_temperature():
    """Pi at every sampled frequency for a transition of 0.01 Ha at beta = 100,
    against the sum over all pairs. A product of a hole and a particle sum with
    doubled weight counts such a pair and its mirror twice."""
    s = _small_gap()
    grid = TimeFrequencyGrid.ir(s.beta, 1.5, statistics='boson')
    Pi = thcrpa.polarizability_all_q_imaginary_time(s.X, s.e, s.occ, grid,
                                                    s.kmesh, mu=s.mu)
    direct = thcrpa.polarizability_all_q_imaginary_time(
        s.X, s.e, s.occ, grid, s.kmesh, mu=s.mu, kplus=s.kplus, use_fft=False)
    assert abs(Pi - direct).max() < 1e-12 * abs(Pi).max()
    for q in range(2):
        ref = _pi_all_pairs(s.X, s.e, s.occ, s.kplus, q, grid.omega_points, s.beta)
        dev = abs(Pi[q] - ref).max() / abs(ref).max()
        assert dev < 1e-7, (q, dev)


def test_integer_occupations_of_a_small_gap_are_refused():
    """The same levels unsmeared: their occupations are not those of beta = 100,
    whether the count is the same at both k-points or not."""
    s = _small_gap()
    grid = TimeFrequencyGrid.ir(s.beta, 1.5, statistics='boson')
    for occ in ([[2., 2., 0.], [2., 0., 0.]], [[2., 2., 0.], [2., 2., 0.]]):
        with pytest.raises(ValueError, match='not the Fermi function'):
            thcrpa.polarizability_all_q_imaginary_time(s.X, s.e, np.array(occ),
                                                       grid, s.kmesh, mu=s.mu)


@pytest.mark.parametrize('coupling', [0.1, 10.0])
def test_grand_potential_against_the_sum_term_by_term(coupling):
    """The fit at tau = 0 against the Matsubara sum written out. At the strong
    coupling the RPA excitations lie above 1.5 times the largest transition, and
    the range of the grid follows them: with the unextended range the energy is
    wrong."""
    s = _small_gap(coupling)
    ref = _matsubara_sum(
        lambda q, nu: _pi_all_pairs(s.X, s.e, s.occ, s.kplus, q, nu, s.beta),
        s.V, s.beta, 20000)
    grid, Pi = thcrpa.polarizability_matsubara(s.X, s.V, s.e, s.occ, s.beta, s.mu,
                                               s.kmesh)
    e_c, per_q, residual = thcrpa.rpa_grand_potential_matsubara(Pi, s.V, grid)
    print(f'coupling {coupling}: range {grid.meta["omega_max"]:.2f} Ha, '
          f'relative deviation {e_c / ref - 1.0:.1e}, residual {residual:.1e}')
    assert abs(e_c / ref - 1.0) < 1e-5, (e_c, ref)
    assert abs(per_q.sum() / 2 - e_c) < 1e-14 * abs(e_c)

    short = 1.5 * np.ptp(s.e)
    if coupling > 1.0:
        assert grid.meta['omega_max'] > 2.0 * short
        grid = TimeFrequencyGrid.ir(s.beta, short, statistics='boson')
        Pi = thcrpa.polarizability_all_q_imaginary_time(s.X, s.e, s.occ, grid,
                                                        s.kmesh, mu=s.mu)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', thcrpa.MatsubaraFitInaccurate)
            e_short = thcrpa.rpa_grand_potential_matsubara(Pi, s.V, grid)[0]
        assert abs(e_short / ref - 1.0) > 1e-4, (e_short, ref)


def test_spectral_bound_encloses_the_rpa_excitations():
    """The bound from one high frequency against the RPA excitation energies of
    the listed pairs."""
    s = _small_gap(3.0)
    e_max = np.ptp(s.e)
    nu = 20.0 * e_max
    largest, Pi = 0.0, []
    for q in range(2):
        pairs = [thcrpa.pair_factor_q(s.X, s.e, s.occ, s.kplus, q, k, 1e-12)
                 for k in range(2)]
        B = np.concatenate([b for b, _ in pairs], axis=1)
        D = np.concatenate([d for _, d in pairs])
        r = np.sqrt(D)
        K = 2.0 * r[:, None] * (B.T @ s.V[q] @ B.conj()) * r / 2      # 2 / Nk
        largest = max(largest, np.linalg.eigvalsh(np.diag(D ** 2) + K).max() ** 0.5)
        Pi.append(_pi_all_pairs(s.X, s.e, s.occ, s.kplus, q, [nu], s.beta)[0])
    bound = thcrpa.rpa_spectral_bound(Pi, s.V, nu, e_max)
    assert largest <= bound <= 1.01 * np.hypot(largest, e_max), (largest, bound)


def test_a_poor_matsubara_fit_is_warned_and_flagged():
    """A basis cut at 1e-3 does not carry the integrand: the energy is still
    returned, with the warning and the residual under its flag."""
    s = _small_gap()
    grid, Pi = thcrpa.polarizability_matsubara(s.X, s.V, s.e, s.occ, s.beta, s.mu,
                                               s.kmesh)
    coarse = SimpleNamespace(meta=dict(grid.meta, basis=IRBasis(
        grid.meta['lambda'], eps=1e-3, statistics='boson')))
    flags = {}
    with pytest.warns(thcrpa.MatsubaraFitInaccurate, match='dRPA integrand'):
        e_c, _, residual = thcrpa.rpa_grand_potential_matsubara(Pi, s.V, coarse,
                                                                flags=flags)
    assert np.isfinite(e_c) and flags == {'matsubara_fit_inaccurate': residual}


def test_grand_potential_of_a_gap_is_the_t0_energy(thc):
    """beta -> infinity on a gapped system: the finite-temperature value is the
    T = 0 energy of the frequency route without any correction, with integer and
    with Fermi occupations."""
    cell, kpts, mo, mo_energy, mo_occ, nocc, kplus, X, V = thc
    from src.SingleReference.Periodic.pbc_rpa import build_freq_grid
    freqs, wts = build_freq_grid(mo_energy, nocc, 32)
    ref, _ = thcrpa.rpa_ecorr_from_pi(
        [thcrpa.polarizability_q_frequency(X, mo_energy, mo_occ, kplus, q, freqs)
         for q in range(len(kpts))], V, wts)
    mu = thcrpa.chemical_potential(mo_energy, mo_occ)
    for beta in (100.0, 400.0):
        fermi = 2.0 * expit(-beta * (mo_energy - mu))
        for occ in (mo_occ, fermi):
            grid, Pi = thcrpa.polarizability_matsubara(X, V, mo_energy, occ, beta,
                                                       mu, KMESH)
            e_c = thcrpa.rpa_grand_potential_matsubara(Pi, V, grid)[0]
            print(f'beta {beta:.0f}: finite T - T = 0 = {e_c - ref:.2e} Ha')
            assert abs(e_c - ref) < 1e-7, (beta, e_c, ref)


@pytest.fixture(scope='module')
def metal():
    """fcc Al on 5x1x1 at sigma = 0.02 Ha. pyscf fills eight orbitals on the mesh;
    with one of them at Gamma and the levels at k and -k equal, a pair at the Fermi
    level is partly filled."""
    cell = gto.Cell()
    cell.atom, cell.a = 'Al 0 0 0', 2.025 * (np.ones((3, 3)) - np.eye(3))
    cell.basis, cell.pseudo, cell.verbose = 'gth-szv', 'gth-pbe', 0
    cell.build()
    kpts = cell.make_kpts([5, 1, 1])
    mf = addons.smearing_(dft.KRKS(cell, kpts, xc='pbe').density_fit(), sigma=0.02,
                          method='fermi')
    mf.conv_tol = 1e-10
    mf.kernel()
    assert mf.converged
    occ = np.asarray(mf.mo_occ)
    print(f'{occ.sum():.8f} electrons, occupations\n'
          f'{np.array2string(occ, precision=6, suppress_small=True)}')
    assert ((occ > 0.01) & (occ < 1.99)).any(), 'no partly filled state'
    X, V, _ = build_isdf_kpts(cell, [np.asarray(c) for c in mf.mo_coeff], kpts,
                              alpha=12)
    return SimpleNamespace(cell=cell, mf=mf, X=X, V=V, occ=occ,
                           e=np.asarray(mf.mo_energy), beta=beta_from_mf(mf),
                           mu=fermi_level_from_mf(mf), kmesh=[5, 1, 1],
                           kplus=get_momentum_transfer_map(cell, kpts))


#: occupation difference below which the frequency route is made to drop a pair in
#: the comparison of the routes: far below its default, so that only pairs of
#: equal energy are missing there
EQUAL_OCCUPATION = 1e-9


def _static_term(s, q):
    """What the frequency route lacks at nu = 0, from its definition:
    -(1/Nk) sum (-df/de) conj(B) B^T over the ordered pairs of equal energy that
    it does not list, with -df/de = beta f (2 - f) / 2."""
    term = 0.0
    for k in range(len(s.X)):
        kq = s.kplus[q, k]
        m, n = np.nonzero(
            (abs(s.e[k][:, None] - s.e[kq][None, :]) < 1e-7)
            & (abs(s.occ[k][:, None] - s.occ[kq][None, :]) <= EQUAL_OCCUPATION))
        B = s.X[k][:, m].conj() * s.X[kq][:, n]
        f = s.occ[k][m]
        term = term - (B.conj() * (0.5 * s.beta * f * (2.0 - f))) @ B.T / len(s.X)
    return term


def test_time_and_frequency_route_of_a_metal_differ_by_the_static_term(metal):
    """With fractional occupations Pi of the two routes agrees at every bosonic
    frequency but zero, and at zero it differs by -df/de summed over the pairs of
    equal energy, no more and no less."""
    s = metal
    grid, Pi = thcrpa.polarizability_matsubara(s.X, s.V, s.e, s.occ, s.beta, s.mu,
                                               s.kmesh)
    nu = grid.omega_points
    assert nu[0] == 0.0 and (nu[1:] > 0.0).all()
    size = 0.0
    for q in range(len(Pi)):
        top = abs(Pi[q]).max()
        listed = thcrpa.polarizability_q_frequency(
            s.X, s.e, s.occ, s.kplus, q, nu, threshold=EQUAL_OCCUPATION)
        for i in range(1, len(nu)):
            assert abs(Pi[q][i] - listed[i]).max() < 1e-5 * top, (q, nu[i])
        term = _static_term(s, q)
        assert abs(Pi[q][0] - listed[0] - term).max() < 1e-5 * top, q
        size = max(size, abs(term).max() / top)
        # as the frequency route runs by default
        listed = thcrpa.polarizability_q_frequency(s.X, s.e, s.occ, s.kplus, q, nu)
        assert abs(Pi[q][1:] - listed[1:]).max() < 1e-4 * top
    print(f'static term: {size:.2f} of the largest element of Pi')
    assert size > 0.01


def test_grand_potential_of_a_metal(metal):
    """The driver on a smeared metal, beta and mu from the mean field, against
    the Matsubara sum over Pi of the FREQUENCY route with the static term added at
    nu = 0. The reference is that sum, not the energy the frequency route returns:
    that one is the T = 0 integral, in which the term has no weight, so adding it
    there would change nothing. Without the term the sum is another number."""
    s = metal

    def listed(q, nu):
        return thcrpa.polarizability_q_frequency(s.X, s.e, s.occ, s.kplus, q, nu,
                                                 threshold=EQUAL_OCCUPATION)

    def completed(q, nu):
        Pi = listed(q, nu)
        Pi[0] += _static_term(s, q)
        return Pi

    ref = _matsubara_sum(completed, s.V, s.beta, 3000)
    without = _matsubara_sum(listed, s.V, s.beta, 3000)
    e_c, diag = thcrpa.rpa_ecorr_thc(s.cell, s.mf, alpha=12, route='time')
    e_freq, _ = thcrpa.rpa_ecorr_thc(s.cell, s.mf, alpha=12, route='frequency')
    print(f'time route {e_c:.8f}, sum with the term {ref:.8f}, without '
          f'{without:.8f}, frequency integral {e_freq:.8f} Ha')
    assert diag['beta'] == s.beta and abs(diag['mu'] - s.mu) < 1e-12
    assert abs(e_c - ref) < 1e-6, (e_c, ref)
    assert abs(e_c - without) > 1e-5, (e_c, without)


def test_grand_potential_of_a_metal_does_not_depend_on_the_grid(metal):
    """Fractional occupations at two ranges of the IR basis."""
    s = metal
    e_max = np.ptp(s.e)
    grid, Pi = thcrpa.polarizability_matsubara(s.X, s.V, s.e, s.occ, s.beta, s.mu,
                                               s.kmesh)
    first = thcrpa.rpa_grand_potential_matsubara(Pi, s.V, grid)[0]
    wide = TimeFrequencyGrid.ir(s.beta, 3.0 * grid.meta['omega_max'],
                                statistics='boson')
    assert wide.nfreq > grid.nfreq and grid.meta['omega_max'] >= 1.5 * e_max
    Pi = thcrpa.polarizability_all_q_imaginary_time(s.X, s.e, s.occ, wide, s.kmesh,
                                                    mu=s.mu)
    second = thcrpa.rpa_grand_potential_matsubara(Pi, s.V, wide)[0]
    assert abs(first - second) < 1e-6, (first, second)


@pytest.mark.parametrize('method, beta', [
    ('Fermi', None),          # pyscf compares the name without case
    ('gaussian', 100.0),      # a gap: the occupations are 0 and 2 all the same
])
def test_time_route_takes_the_smearing_of_a_gapped_mean_field(method, beta):
    cell = _diamond()
    mf = addons.smearing_(scf.KRHF(cell, cell.make_kpts([2, 1, 1])).density_fit(),
                          sigma=0.01, method=method)
    mf.kernel()
    assert mf.converged
    e_c, diag = thcrpa.rpa_ecorr_thc(cell, mf, alpha=12, route='time', beta=beta)
    e_freq, _ = thcrpa.rpa_ecorr_thc(cell, mf, alpha=12, route='frequency', beta=0)
    assert abs(diag['beta'] - 100.0) < 1e-10
    assert abs(e_c - e_freq) < 1e-6, (e_c, e_freq)


def _filled(method, sigma=0.02):
    """Occupations of a metal as pyscf fills them, no SCF: a cell with two k-points
    and given orbital energies, mu near the middle of the partly filled levels."""
    cell = gto.Cell()
    cell.atom, cell.a = 'Al 0 0 0', 2.025 * (np.ones((3, 3)) - np.eye(3))
    cell.basis, cell.pseudo, cell.verbose = 'gth-szv', 'gth-pbe', 0
    cell.build()
    mf = addons.smearing_(scf.KRHF(cell, cell.make_kpts([2, 1, 1])), sigma=sigma,
                          method=method)
    mf.mo_energy = np.array([[-0.3, 0.00, 0.03, 0.5], [-0.2, 0.01, 0.05, 0.6]])
    mf.mo_coeff = [np.eye(4)] * 2
    mf.mo_occ = np.asarray(mf.get_occ(mf.mo_energy))
    assert ((mf.mo_occ > 0.1) & (mf.mo_occ < 1.9)).any()
    return cell, mf


@pytest.mark.parametrize('module, run', [
    (thcrpa, lambda cell, mf, beta: thcrpa.rpa_ecorr_thc(
        cell, mf, alpha=12, route='time', beta=beta)),
    (thcgw, lambda cell, mf, beta: thcgw.qp_energy_thc(
        cell, mf, alpha=12, states=[1], beta=beta,
        exchange_minus_vxc=thcgw.as_exchange_correction([0.0], None))),
], ids=['rpa', 'gw'])
def test_occupations_of_another_smearing_are_refused_before_the_factorization(
        module, run, monkeypatch):
    """A metal filled by a Gaussian, or by the Fermi function of another
    temperature, stops before the interpolation points are built; the Fermi
    occupations of this temperature reach them, whatever the case of the name."""
    class Reached(Exception):
        pass

    def build(*args, **kw):
        raise Reached

    monkeypatch.setattr(module, 'build_isdf_kpts', build)
    with pytest.raises(ValueError, match="method='fermi'"):
        run(*_filled('gaussian'), 50.0)
    with pytest.raises(ValueError, match='not the Fermi function'):
        run(*_filled('fermi'), 100.0)
    with pytest.raises(Reached):
        run(*_filled('FERMI'), 50.0)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-s']))
