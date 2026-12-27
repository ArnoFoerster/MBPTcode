"""Validation of the self-contained periodic RI-RPA (k-point direct RPA) and the
AUTO Fermi-Dirac Coulomb damping.

Oracles:
  A  Gamma-only RI-RPA  ==  molecular pyscf gw.rpa.RPA        (absolute scale)
  B  2x1x1 RI-RPA       ==  GDF k-RPA via pyscf krgw_ac        (q-summation)
  C  2x1x1 RI-RPA /cell ==  Gamma 2x1x1 supercell             (kernel-agnostic, exact)
  G  gauss_legendre     ==  minimax (repo grids) at converged nw
  D  fixed-r0 damped 2x1x1/cell == Gamma supercell            (damped kernel assembly)
  E  indefinite Coulomb metric raises instead of being silently truncated
  I  k-mesh from -1/3      ==  the same points from Gamma; from -1/4: GDF route
  J  a filling picked among equal levels, or unequal at k and -k, is refused
  L  a filling that changes with k, or holds other electrons than the cell, warns
  M  a Gaussian smearing width scales no grid
  K  a frequency grid too narrow for the transitions warns
  N  the default fitting basis: its shells, what it leaves of the products, its linear dependencies
  H  a metal: ri_rpa_ecorr   ==  the occupation-weighted integrals route

Run from the repo root:  python tests/test_pbc_rpa.py
"""
import inspect
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from types import SimpleNamespace

import numpy as np
import pytest
from pyscf.df import addons
from pyscf.pbc import gto, scf, tools
from pyscf.pbc.df import ft_ao
from pyscf.pbc.tools import super_cell

from src.Base.numerics.constants import PBC_RPA_NFREQ
from src.SingleReference.Periodic.pbc_isdf_rpa import (frequency_grid, rpa_ecorr_thc,
                                                       rpa_ecorr_thc_streaming)
from src.SingleReference.Periodic.pbc_rpa import (FrequencyGridTooNarrow, build_freq_grid,
                                                  check_reference_filling,
                                                  ElectronCountDiffers, FillingChangesWithK)
from src.SingleReference.Periodic.pbc_rpa import (EVEN_TEMPERED, coulomb_metric_inv_sqrt,
                                                  even_tempered_fitting_basis, make_auxcell, ri_rpa_ecorr,
                                                  ri_rpa_ecorr_from_dfints)
from src.SingleReference.Periodic.pbc_rpa_damping import (make_coulG_damped,
                                                          nyquist_params)
from src.SingleReference.Periodic.pbc_damped_integrals import build_dfintegrals_coulG
from src.SingleReference.Periodic.pbc_integrals import PBCDFIntegrals
from tests.pins import assert_same

NW = 24
MESH = [15, 15, 15]


def _hchain_cell():
    cell = gto.Cell()
    cell.atom = 'H 0 0 0; H 0 0 1.4'
    cell.a = np.diag([4.0, 4.0, 2.8])
    cell.basis = 'gth-szv'
    cell.pseudo = 'gth-pade'
    cell.precision = 1e-8
    cell.verbose = 0
    cell.build()
    return cell


# ---- GDF k-RPA oracle (rides pyscf krgw_ac; validation cross-check only) ----
def _gdf_krpa_ecorr(kmf, nw=NW):
    from pyscf import lib
    from pyscf.pbc.gw import krgw_ac
    from pyscf.pbc.gw.krgw_ac import get_rho_response, _conc_mos
    from pyscf.ao2mo import _ao2mo
    from src.Base.utils.grids.grids import gauss_legendre_grid
    einsum = lib.einsum

    gw = krgw_ac.KRGWAC(kmf); gw.fc = False
    old_rho_response = 'gw' in inspect.signature(get_rho_response).parameters
    mf = gw._scf
    # newer pyscf leaves these None until kernel(); nmo and the response read them
    for name in ('mo_occ', 'mo_coeff', 'mo_energy'):
        if getattr(gw, name, None) is None:
            setattr(gw, name, np.array(getattr(mf, name), copy=True))
    mo_energy = np.array(mf.mo_energy); mo_coeff = np.array(mf.mo_coeff)
    nkpts = gw.nkpts; kpts = gw.kpts; nmo = gw.nmo; mydf = gw.with_df
    kscaled = gw.mol.get_scaled_kpts(kpts); kscaled -= kscaled[0]
    freqs, wts = gauss_legendre_grid(nw, w0=0.5)
    e_corr = 0.0
    for kL in range(nkpts):
        Lij = []; kidx = np.zeros((nkpts), dtype=np.int64)
        for i, kpti in enumerate(kpts):
            for j, kptj in enumerate(kpts):
                kc = -kscaled[i] + kscaled[j] + kscaled[kL]
                if np.linalg.norm(np.round(kc) - kc) < 1e-12:
                    kidx[i] = j
                    Lpq = []
                    for LpqR, LpqI, sign in mydf.sr_loop(
                            [kpti, kptj], max_memory=0.1 * mf.max_memory, compact=False):
                        Lpq.append(LpqR + LpqI * 1.0j)
                    Lpq = np.vstack(Lpq).reshape(-1, nmo ** 2)
                    moij, ijslice = _conc_mos(mo_coeff[i], mo_coeff[j])[2:]
                    Lij_out = _ao2mo.r_e2(Lpq, moij, ijslice, [], None, out=None)
                    Lij.append(Lij_out.reshape(-1, nmo, nmo))
        Lij = np.asarray(Lij); naux = Lij.shape[1]
        for w in range(nw):
            if old_rho_response:     # pyscf < 2.14: (gw, omega, mo_energy, Lpq, kL, kidx)
                Pi = get_rho_response(gw, freqs[w], mo_energy, Lij, kL, kidx)
            else:                    # pyscf >= 2.14: (omega, mo_energy, Lia, kidx)
                Lia = np.ascontiguousarray(Lij[:, :, :gw.nocc, gw.nocc:])
                Pi = get_rho_response(freqs[w], mo_energy, Lia, kidx)
            sign, logdet = np.linalg.slogdet(np.eye(naux) - Pi)
            e_corr += wts[w] / (2.0 * np.pi) * (logdet + np.trace(Pi).real)
    return e_corr / nkpts


def test_gamma_vs_molecular():
    """A: Gamma-only periodic RI-RPA reproduces the molecular RPA correlation energy."""
    cell = _hchain_cell()
    kmf = scf.KRHF(cell, cell.make_kpts([1, 1, 1])); kmf.exxdiv = None; kmf.kernel()
    ec = ri_rpa_ecorr(kmf, nw=NW, mesh=MESH)
    from pyscf.gw.rpa import RPA
    mf = scf.RHF(cell, exxdiv=None).density_fit(); mf.kernel()
    rpa = RPA(mf); rpa.kernel(nw=NW)
    diff = abs(ec - rpa.e_corr)
    print(f"  [A] RI-RPA Gamma={ec: .8f}  molecular={rpa.e_corr: .8f}  diff={diff:.2e}")
    assert diff < 5e-4, diff        # RI + FFT-mesh vs GDF


def test_kmesh_vs_gdf_and_supercell():
    """B + C: q-summation vs GDF krpa, and exact k-mesh <-> Gamma-supercell identity."""
    cell = _hchain_cell()
    kmf = scf.KRHF(cell, cell.make_kpts([2, 1, 1])); kmf.exxdiv = None; kmf.kernel()
    ec_k = ri_rpa_ecorr(kmf, nw=NW, mesh=MESH)

    kmf2 = scf.KRHF(cell, cell.make_kpts([2, 1, 1])).density_fit()
    kmf2.exxdiv = None; kmf2.kernel()
    ec_gdf = _gdf_krpa_ecorr(kmf2, nw=NW)
    print(f"  [B] RI-RPA 2x1x1={ec_k: .8f}  GDF krpa={ec_gdf: .8f}  diff={abs(ec_k-ec_gdf):.2e}")
    assert abs(ec_k - ec_gdf) < 5e-4, abs(ec_k - ec_gdf)

    scell = super_cell(cell, [2, 1, 1]); scell.verbose = 0
    smf = scf.KRHF(scell, scell.make_kpts([1, 1, 1])); smf.exxdiv = None; smf.kernel()
    ec_s = ri_rpa_ecorr(smf, nw=NW, mesh=[MESH[0]*2, MESH[1], MESH[2]]) / 2.0
    print(f"  [C] RI-RPA 2x1x1/cell={ec_k: .8f}  Gamma supercell={ec_s: .8f}  diff={abs(ec_k-ec_s):.2e}")
    assert abs(ec_k - ec_s) < 1e-7, abs(ec_k - ec_s)


def test_grids_gauss_legendre_vs_minimax():
    """G: the repo gauss_legendre and minimax grids agree at converged nw."""
    cell = _hchain_cell()
    kmf = scf.KRHF(cell, cell.make_kpts([2, 1, 1])); kmf.exxdiv = None; kmf.kernel()
    ec_gl = ri_rpa_ecorr(kmf, nw=16, mesh=MESH, grid='gauss_legendre')
    ec_mm = ri_rpa_ecorr(kmf, nw=16, mesh=MESH, grid='minimax')
    print(f"  [G] gauss_legendre={ec_gl: .8f}  minimax={ec_mm: .8f}  diff={abs(ec_gl-ec_mm):.2e}")
    assert abs(ec_gl - ec_mm) < 1e-5, abs(ec_gl - ec_mm)


def test_damped_kernel_supercell_identity():
    """D: at fixed r0 the damped kernel preserves the k-mesh <-> supercell identity."""
    cg = make_coulG_damped(r0=8.0, beta=2.0)
    cell = _hchain_cell()
    kmf = scf.KRHF(cell, cell.make_kpts([2, 1, 1])); kmf.exxdiv = None; kmf.kernel()
    ec_k = ri_rpa_ecorr(kmf, nw=NW, mesh=MESH, coulG_fn=cg)
    scell = super_cell(cell, [2, 1, 1]); scell.verbose = 0
    smf = scf.KRHF(scell, scell.make_kpts([1, 1, 1])); smf.exxdiv = None; smf.kernel()
    ec_s = ri_rpa_ecorr(smf, nw=NW, mesh=[MESH[0]*2, MESH[1], MESH[2]], coulG_fn=cg) / 2.0
    print(f"  [D] damped 2x1x1/cell={ec_k: .8f}  Gamma supercell={ec_s: .8f}  diff={abs(ec_k-ec_s):.2e}")
    assert abs(ec_k - ec_s) < 1e-6, abs(ec_k - ec_s)


def test_weighted_q_sum_reduces_to_uniform():
    """[F] The weighted-q sum reduces EXACTLY to the hardcoded uniform average.

    `ri_rpa_ecorr_from_dfints` sums E_c(Q) over whatever transfers its integrals
    object carries, with weights; `ri_rpa_ecorr` hardcodes a uniform 1/nkpts
    average over the regular mesh. Handed regular-grid integrals the two are the
    same sum, so they must agree to machine precision.

    This is the ONLY thing pinning the weighted path -- w_Q = 1/nkpts is the only weighting anything constructs, so
    a regression in the weighted sum would otherwise be invisible.
    """
    cell = _hchain_cell()
    kmf = scf.KRHF(cell, cell.make_kpts([2, 1, 1]))
    kmf.exxdiv = None
    kmf.conv_tol = 1e-10
    kmf.kernel()
    ref = ri_rpa_ecorr(kmf, nw=NW, mesh=MESH)
    ec = ri_rpa_ecorr_from_dfints(build_dfintegrals_coulG(kmf, mesh=MESH), nw=NW)
    print(f"  [F] weighted-q={ec: .10f}  uniform={ref: .10f}  diff={abs(ec - ref):.2e}")
    assert abs(ec - ref) < 1e-12, abs(ec - ref)


def test_a_mesh_that_does_not_start_at_gamma():
    """[I] The energy depends on the set of k-points, not on the first of the list.
    -1/3, 0, 1/3 are the points 2/3, 0, 1/3 of the Gamma mesh, with its orbitals; the
    half-step mesh -1/4, 1/4 goes against the GDF integrals of the same mean field."""
    cell = _hchain_cell()
    kmf = scf.KRHF(cell, cell.make_kpts([3, 1, 1]), exxdiv=None)
    kmf.kernel()
    shifted = cell.make_kpts([3, 1, 1], with_gamma_point=False)
    order = [2, 0, 1]
    moved = SimpleNamespace(cell=cell, kpts=shifted,
                            **{name: np.asarray(getattr(kmf, name))[order]
                               for name in ('mo_coeff', 'mo_energy', 'mo_occ')})
    ref, ec = ri_rpa_ecorr(kmf, nw=NW, mesh=MESH), ri_rpa_ecorr(moved, nw=NW, mesh=MESH)
    print(f"  [I] from -1/3={ec: .10f}  from Gamma={ref: .10f}  diff={abs(ec - ref):.2e}")
    assert abs(ec - ref) < 1e-9, abs(ec - ref)

    half = scf.KRHF(cell, cell.make_kpts([2, 1, 1], with_gamma_point=False),
                    exxdiv=None).density_fit()
    half.kernel()
    ec = ri_rpa_ecorr(half, nw=NW, mesh=MESH)
    ref = ri_rpa_ecorr_from_dfints(PBCDFIntegrals.from_scf(cell, half), nw=NW)
    print(f"  [I] from -1/4={ec: .8f}  GDF={ref: .8f}  diff={abs(ec - ref):.2e}")
    assert abs(ec - ref) < 5e-4, abs(ec - ref)      # RI + FFT mesh vs GDF, as in [B]


def test_a_mesh_without_the_inverse_points_is_refused():
    cell = _hchain_cell()
    kpts = cell.make_kpts([2, 1, 1], scaled_center=[0.1, 0.0, 0.0])
    twisted = SimpleNamespace(cell=cell, kpts=kpts, mo_coeff=np.tile(np.eye(2), (2, 1, 1)),
                              mo_energy=np.tile([-0.5, 0.4], (2, 1)),
                              mo_occ=np.tile([2.0, 0.0], (2, 1)))
    with pytest.raises(ValueError, match='-k for every k'):
        ri_rpa_ecorr(twisted, nw=NW, mesh=MESH)
    with pytest.raises(ValueError, match='-k for every k'):
        ri_rpa_ecorr_from_dfints(build_dfintegrals_coulG(twisted, mesh=MESH), nw=NW)


@pytest.mark.parametrize('mo_occ, sigma', [
    ([[2.0, 0.0], [2.0, 2.0]], None),              # odd electron count: 1 and 2 filled levels
    ([[2.0, 0.3], [1.8, 1.2]], 0.05)])
def test_occupations_of_a_metal(mo_occ, sigma):
    """[H] ri_rpa_ecorr takes the occupations of every k-point: one energy with the
    occupation-weighted response of the integrals route, counts that change with k and
    partly filled levels included."""
    cell = _hchain_cell()
    kpts = cell.make_kpts([2, 1, 1])
    kmf = scf.KRHF(cell, kpts, exxdiv=None)
    kmf.kernel()
    metal = SimpleNamespace(cell=cell, kpts=kpts, mo_coeff=kmf.mo_coeff, sigma=sigma,
                            mo_energy=np.array([[-0.5, 0.4], [-0.3, 0.1]]),
                            mo_occ=np.array(mo_occ))
    ec = ri_rpa_ecorr(metal, nw=NW, mesh=MESH)
    ref = ri_rpa_ecorr_from_dfints(build_dfintegrals_coulG(metal, mesh=MESH), nw=NW)
    print(f"  [H] metal={ec: .10f}  integrals route={ref: .10f}  diff={abs(ec - ref):.2e}")
    assert ec < -1e-4
    assert abs(ec - ref) < 1e-12, abs(ec - ref)


def _metal(cell, kpts, mo_energy, mo_occ):
    nmo = len(mo_energy[0])
    return SimpleNamespace(cell=cell, kpts=kpts, sigma=None, mo_energy=np.array(mo_energy),
                           mo_occ=np.array(mo_occ), mo_coeff=np.tile(np.eye(nmo), (len(kpts), 1, 1)))


def _drivers(metal, flags=None):
    """Every RPA driver of the periodic code on one mean field."""
    cell = metal.cell
    return {'ri_rpa_ecorr': lambda: ri_rpa_ecorr(metal, nw=NW, mesh=MESH, flags=flags),
            'from_dfints': lambda: ri_rpa_ecorr_from_dfints(
                build_dfintegrals_coulG(metal, mesh=MESH), nw=NW, flags=flags),
            'thc frequency': lambda: rpa_ecorr_thc(cell, metal, alpha=6, nw=NW),
            'thc time': lambda: rpa_ecorr_thc(cell, metal, alpha=6, route='time'),
            'thc streaming': lambda: rpa_ecorr_thc_streaming(cell, metal, alpha=6, nw=NW,
                                                             flags=flags)}


def test_a_filling_picked_among_equal_levels_is_refused():
    """[J] Without smearing a filled and an empty level that differ by noise leave the
    response undefined, and so does a filling that differs between k and -k. Partly
    filled levels pass."""
    cell = _hchain_cell()
    kpts = cell.make_kpts([2, 1, 1])
    equal = _metal(cell, kpts, [[-0.5, 0.1 + 1e-10], [-0.3, 0.1]], [[2.0, 0.0], [2.0, 2.0]])
    for name, run in _drivers(equal).items():
        with pytest.raises(ValueError, match=r'filled at k-point\(s\) 1 .*empty at k-point\(s\) 0 '):
            run()
    three = cell.make_kpts([3, 1, 1])
    lopsided = _metal(cell, three, [[-0.5, 0.6], [-0.3, 0.1], [-0.3, 0.3]],
                      [[2.0, 0.0], [2.0, 2.0], [2.0, 0.0]])
    for name, run in _drivers(lopsided).items():
        with pytest.raises(ValueError, match='at its inverse'):
            run()
    check_reference_filling([[-0.5, 0.1], [-0.3, 0.1]], [[2.0, 1.0], [2.0, 1.0]], cell, kpts)


def test_a_filling_that_changes_with_k_warns():
    """[L] The level at -0.1 Ha is the same at both k-points; the one the mean field
    filled carries a Madelung constant of -0.3 Ha, so no gap is small. The number of
    filled levels tells. A second mean field has two electrons too many. Both are
    flagged by every driver, and an insulator by none."""
    cell = _hchain_cell()
    kpts = cell.make_kpts([2, 1, 1])
    levels = [[-0.8, -0.1 - 0.3], [-0.1, 0.5]]
    cut = _metal(cell, kpts, levels, [[2.0, 2.0], [0.0, 0.0]])
    charged = _metal(cell, kpts, [[-0.8, 0.5], [-0.4, -0.1]], [[2.0, 0.0], [2.0, 2.0]])
    insulator = _metal(cell, kpts, [[-0.8, 0.5], [-0.4, 0.6]], [[2.0, 0.0], [2.0, 0.0]])

    def flags_of(metal, name):
        flags = {}
        try:
            out = _drivers(metal, flags)[name]()
        except NotImplementedError:          # one filling for all k-points
            assert name == 'thc time'
            return None
        return out[1]['numerical_flags'] if name.startswith('thc') and name != 'thc streaming' else flags

    for name in _drivers(cut):
        with pytest.warns(FillingChangesWithK, match='which levels it filled'):
            flags = flags_of(cut, name)
        if flags is not None:
            assert flags['filling_changes_with_k'] == [2, 0], name
            assert 'electron_count_differs' not in flags, name
        with pytest.warns(ElectronCountDiffers, match='hold 6 electrons .* cell has 4 '):
            flags = flags_of(charged, name)
        assert flags is None or flags['electron_count_differs'] == 2.0, name
        with warnings.catch_warnings():
            warnings.simplefilter('error', FillingChangesWithK)
            warnings.simplefilter('error', ElectronCountDiffers)
            flags_of(insulator, name)


def test_a_star_cut_by_hartree_fock_warns():
    """[L] fcc hydrogen, one electron per atom, on 2x2x2: four filled levels for Gamma
    and the four equivalent L points. The exchange lowers the three L levels that are
    filled far below the fourth, so the choice confirms itself and shows no small gap."""
    cell = gto.M(atom='H 0 0 0', a=1.5 * (np.ones((3, 3)) - np.eye(3)), basis='gth-szv',
                 pseudo='gth-pade', precision=1e-8, verbose=0)
    kpts = cell.make_kpts([2, 2, 2])
    mf = scf.KRHF(cell, kpts)                                  # exxdiv='ewald'
    hcore, overlap = mf.get_hcore(), mf.get_ovlp()

    def levels(dm):
        e, c = mf.eig(hcore + mf.get_veff(cell, dm), overlap)
        return np.array(e), c

    star = [1, 2, 4, 7]                                        # an odd number of halves
    e, c = levels(mf.get_init_guess())
    assert np.ptp(e[star]) < 1e-5 and e[star].max() < e[[3, 5, 6]].min()
    occ = np.zeros((8, 1))
    occ[[0, 1, 2, 4]] = 2.0
    e, c = levels(mf.make_rdm1(c, occ))
    assert np.array_equal(np.array(mf.get_occ(e)), occ)
    split = float(e[7, 0] - e[[1, 2, 4]].max())
    print(f'  [L] the empty L level lies {split:.3f} Ha above the filled ones')
    assert split > 0.01
    flags = {}
    with pytest.warns(FillingChangesWithK):
        check_reference_filling(e, occ, cell, kpts, flags)
    assert list(flags) == ['filling_changes_with_k']


def test_a_gaussian_width_is_no_temperature():
    """[M] A gapped mean field with Gaussian smearing has the occupations of one without,
    and every driver gives the same energy for both."""
    cell = _hchain_cell()
    plain, gaussian = (_metal(cell, cell.make_kpts([2, 1, 1]), [[-0.8, 0.5], [-0.4, 0.6]],
                              [[2.0, 0.0], [2.0, 0.0]]) for _ in range(2))
    gaussian.sigma, gaussian.smearing_method = 0.01, 'gaussian'
    for name in _drivers(plain):
        ref, e_c = (_drivers(mf)[name]() for mf in (plain, gaussian))
        if isinstance(ref, tuple):
            ref, e_c = ref[0], e_c[0]
        assert e_c == ref, name


def test_a_grid_too_narrow_for_the_transitions_warns():
    """[K] The default grid integrates windows e_max/e_min of gapped systems without a
    word; a small real gap makes it too narrow, on both routes, and is flagged. More
    points, or the temperature of a smeared metal, take the warning away. A temperature
    alone does not: a transition from 2 to 0 below it keeps its full weight."""
    def levels(gap, occ=(2.0, 2.0, 0.0, 0.0)):
        return np.array([[-1.0, 0.0, gap, 1.0]]), np.array([occ])

    grids = {'density fitting': lambda e, f, nw, **kw: build_freq_grid(e, None, nw, mo_occ=f, **kw),
             'thc': frequency_grid}
    for name, grid in grids.items():
        with warnings.catch_warnings():
            warnings.simplefilter('error', FrequencyGridTooNarrow)
            for ratio in (2.0, 10.0, 100.0, 250.0):
                grid(*levels(2.0 / ratio), PBC_RPA_NFREQ)
            grid(*levels(2e-3), 160)
            grid(*levels(1e-6, (2.0, 1.5, 0.5, 0.0)), PBC_RPA_NFREQ, beta=100.0)
        with pytest.warns(FrequencyGridTooNarrow):
            grid(*levels(1e-6), PBC_RPA_NFREQ, beta=100.0)
        for ratio in (1e4, 1e6):
            flags = {}
            with pytest.warns(FrequencyGridTooNarrow, match='not reliable'):
                grid(*levels(2.0 / ratio), PBC_RPA_NFREQ, flags=flags)
            print(f"  [K] {name}: e_max/e_min={ratio:.0e} error={flags['frequency_grid_too_narrow']:.2f}")

    cell = _hchain_cell()
    small_gap = _metal(cell, cell.make_kpts([2, 1, 1]), [[-0.5, 0.1001], [-0.3, 0.1]],
                       [[2.0, 0.0], [2.0, 2.0]])
    flags = {}
    for name, run in _drivers(small_gap, flags).items():
        if name == 'thc time':
            continue                     # it takes one filling for all k-points
        flags.clear()
        with pytest.warns(FrequencyGridTooNarrow):
            out = run()
        seen = out[1]['numerical_flags'] if name == 'thc frequency' else flags
        assert seen['frequency_grid_too_narrow'] > 0.2, name


def test_low_dim_coulomb_metric_rejected():
    """[E] A 2D cell makes the RI-V metric indefinite; that must raise, not truncate.

    pyscf's get_coulG returns v(G=0) = -pi L_z^2 / 2 for cell.dimension == 2, so
    J picks up a negative eigenvalue -- and it is the LARGEST in magnitude, i.e.
    exactly what an `e > tol * e.max()` null-space filter would throw away without
    a word. Also pins the positive-semidefinite path as bit-identical to that
    filter, so 3D results are untouched.
    """
    from pyscf.pbc import tools
    from pyscf.pbc.df import ft_ao
    from pyscf import lib

    cell = gto.Cell()
    cell.atom = 'H 0 0 0; H 0 0 1.4'
    cell.a = np.diag([4.0, 4.0, 12.0])
    cell.basis = 'gth-szv'
    cell.pseudo = 'gth-pade'
    cell.dimension = 2
    cell.mesh = [9, 9, 25]
    cell.verbose = 0
    cell.build()

    aux = make_auxcell(cell, 'weigend')
    Gv, _, kws = cell.get_Gv_weights(cell.mesh)
    q = np.zeros(3)
    vG = tools.get_coulG(cell, k=q, mesh=cell.mesh, Gv=Gv) * np.asarray(kws)
    assert vG.min() < 0, "2D get_coulG is expected to be negative at G=0"
    auxG = ft_ao.ft_ao(aux, Gv, kpt=q)
    J = lib.einsum('gP,gQ->PQ', auxG.conj() * vG[:, None], auxG)

    e = np.linalg.eigvalsh(J)
    assert (e < 0).any() and abs(e.min()) > e.max(), (e.min(), e.max())
    try:
        coulomb_metric_inv_sqrt(J)
    except ValueError as err:
        print(f"  [E] 2D metric rejected (min eig {e.min():.4g}, max {e.max():.4g})")
        assert 'not positive definite' in str(err)
    else:
        raise AssertionError("indefinite Coulomb metric was silently accepted")

    # positive-semidefinite path: unchanged relative to the plain eigenvalue filter
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 12)) + 1j * rng.normal(size=(30, 12))
    P = X.conj().T @ X
    P = np.vstack([np.hstack([P, P[:, :2]]), np.hstack([P[:2], P[:2, :2]])])
    ev, U = np.linalg.eigh(P)
    keep = ev > 1e-10 * ev.max()
    ref = (U[:, keep] * (ev[keep] ** -0.5)) @ U[:, keep].conj().T
    got = coulomb_metric_inv_sqrt(P)
    for part in (np.real, np.imag):
        assert_same(part(got), part(ref), unit='1', quantity='root',
                    label='rank-deficient PSD metric')
    print("  [E] rank-deficient PSD metric: the old filter's to a few ulp")


def _lithium_hydride():
    """LiH in a cell a sixth shorter than the crystal's, and orthonormal orbitals without a mean field. Li has a d shell."""
    a = 3.4
    cell = gto.M(atom=[('Li', (0, 0, 0)), ('H', (a / 2,) * 3)], a=a / 2 * (np.ones((3, 3)) - np.eye(3)), basis='gth-dzvp',
                 pseudo='gth-pade', mesh=MESH, verbose=0)
    kpts = cell.make_kpts([2, 1, 1])
    orbitals = []
    for s in cell.pbc_intor('int1e_ovlp', kpts=kpts):
        e, u = np.linalg.eigh(s)
        orbitals.append(u * e ** -0.5)
    zeros = np.zeros((2, cell.nao))
    return SimpleNamespace(cell=cell, kpts=kpts, mo_coeff=np.array(orbitals), mo_energy=zeros, mo_occ=zeros)


def test_the_energy_names_its_fitting_basis(capsys):
    """With verbose, by name and size; it returns a number and has no other record."""
    cell = _hchain_cell()
    kmf = scf.KRHF(cell, cell.make_kpts([1, 1, 1]), exxdiv=None)
    kmf.kernel()
    for basis, name in ((None, EVEN_TEMPERED), ('weigend', 'weigend')):
        ri_rpa_ecorr(kmf, nw=4, mesh=MESH, verbose=True, **({} if basis is None else {'auxbasis': basis}))
        functions = make_auxcell(kmf.cell, name).nao
        assert f'fitting basis: {name}, {functions} functions' in capsys.readouterr().out


def test_the_default_fitting_basis_is_made_from_the_orbital_basis():
    """pyscf's even-tempered rule where that takes all shells of the orbital basis, as for Si and H; for Li with its
    d shell pyscf stops at l = 2, and the functions up to l = 4 are there."""
    silicon = gto.M(atom='Si 0 0 0; Si 1.36 1.36 1.36', a=2.72 * (np.ones((3, 3)) - np.eye(3)), basis='gth-dzvp', pseudo='gth-pade',
                    verbose=0)
    lithium = _lithium_hydride().cell
    for cell, symbol in ((silicon, 'Si'), (lithium, 'H')):
        got, want = (sorted(basis[symbol]) for basis in (even_tempered_fitting_basis(cell), addons.aug_etb(cell)))
        assert [shell[0] for shell in got] == [shell[0] for shell in want]
        np.testing.assert_allclose([shell[1] for shell in got], [shell[1] for shell in want], rtol=1e-12)
    assert max(shell[0] for shell in addons.aug_etb(lithium)['Li']) == 2
    assert {shell[0] for shell in even_tempered_fitting_basis(lithium)['Li']} == {0, 1, 2, 3, 4}
    assert make_auxcell(silicon).nao == make_auxcell(silicon, EVEN_TEMPERED).nao == 150
    assert make_auxcell(silicon, 'weigend').nao == 102


def test_what_the_fit_leaves_of_the_products():
    """The self-repulsion of the products of orbitals, exact on the same plane waves, can only be missed in part. Dense
    LiH, where some fitting functions are linear dependencies: leaving them out does not hurt, and the integrals say how
    many there are and which basis it was."""
    mf = _lithium_hydride()
    cell, c = mf.cell, mf.mo_coeff[0]
    Gv, _, weight = cell.get_Gv_weights(cell.mesh)
    pair = ft_ao.ft_aopair(cell, Gv, aosym='s1', kpti_kptj=(mf.kpts[0], mf.kpts[0]), q=np.zeros(3)).reshape(-1, cell.nao, cell.nao)
    rho = np.einsum('gpq,pi,qj->gij', pair, c.conj(), c, optimize=True)
    v = tools.get_coulG(cell, k=np.zeros(3), mesh=cell.mesh, Gv=Gv) * weight
    exact = np.einsum('g,gij->ij', v, np.abs(rho) ** 2)
    missing = {}
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        for name, basis in (('default', EVEN_TEMPERED), ('cut at l = 2', addons.aug_etb(cell)), ('weigend', 'weigend')):
            d = build_dfintegrals_coulG(mf, auxbasis=basis)
            left = exact - (np.abs(d.L[0][0]) ** 2).sum(axis=0)
            assert left.min() > -1e-9
            missing[name] = left.max()
            assert d.fit['auxbasis'] == basis and d.fit['functions'] == d.L[0].shape[1] and len(d.fit['dropped']) == 2
            print(f"  [N] {name}: {d.fit['functions']} functions, dropped {d.fit['dropped']}, missing at most {left.max():.4f} Ha")
            if name == 'default':
                assert min(d.fit['dropped']) > 2
    assert missing['default'] < 0.006 < 0.01 < min(missing['cut at l = 2'], missing['weigend'])


if __name__ == '__main__':
    print("test_pbc_rpa:")
    test_gamma_vs_molecular()
    test_kmesh_vs_gdf_and_supercell()
    test_grids_gauss_legendre_vs_minimax()
    test_damped_kernel_supercell_identity()
    test_weighted_q_sum_reduces_to_uniform()
    test_a_mesh_that_does_not_start_at_gamma()
    test_a_mesh_without_the_inverse_points_is_refused()
    test_a_filling_picked_among_equal_levels_is_refused()
    test_a_grid_too_narrow_for_the_transitions_warns()
    test_a_filling_that_changes_with_k_warns()
    test_a_star_cut_by_hartree_fock_warns()
    test_a_gaussian_width_is_no_temperature()
    test_occupations_of_a_metal([[2.0, 0.0], [2.0, 2.0]], None)
    test_occupations_of_a_metal([[2.0, 0.3], [1.8, 1.2]], 0.05)
    test_low_dim_coulomb_metric_rejected()
    test_the_default_fitting_basis_is_made_from_the_orbital_basis()
    test_what_the_fit_leaves_of_the_products()
    print("ALL PASSED")
