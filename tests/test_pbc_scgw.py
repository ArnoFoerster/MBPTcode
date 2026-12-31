"""Fully self-consistent GW for crystals with k-points (`pbc_scgw`), on silicon in a minimal basis.

The cycle:

* With W~ = 0 it is Hartree-Fock: it lands on the KRHF energy, also in a basis with overlap
  directions left out.
* J and K from the factors in memory, split over the ranks, are pyscf's GDF get_jk for any
  Hermitian density, with exxdiv 'ewald' and None, and the SCF run on them is pyscf's KRHF.
* The first cycle is G0W0 on the reference G: Sigma^k(iw_n) in the reference orbitals is the sum
  over the RPA excitations of every transfer q, a route with no IR grid. The mesh is 3x1x1: where
  every q equals -q, the two density-fitting factors of Pi^q can be swapped without changing
  Sigma (5e-12 Ha on 2x2x2, 1.7e-2 Ha on 3x1x1).
* The fixed point does not remember its start (HF or PBE), and a metal keeps its electron count.
* Split over ranks it is the serial run, each rank holding the factors of its own transfers.

The vertex, in the pair space of Nk n^2 pairs per momentum sector:

* Without the W0 terms it is GW on the RPA response.
* A 3x1x1 mesh is the Gamma point of the tripled cell: the correlation energy per cell folds.
* At the mean-field G it is the Casida-route GWGammaInf of `pbc_self_energy`, and with the
  q -> 0 head of W0 that of `pbc_dlin`.
* The nested cycle ends at G with Sigma = Sigma^GWGammaInf[G], and a run cut off after a build
  repeats the uninterrupted one from its checkpoint, also from another mean field of the same
  Hamiltonian. A checkpoint of another Hamiltonian, head or orbital threshold is refused, and a
  stored scGW cycle that had not converged, had looser tolerances or does not say, goes on.
* Over ranks neither the orthonormal orbitals nor the auxiliary functions of two ranks meet.

The mesh symmetry (`pbc_symmetry`), on 3x3x1 (8 operations, 4 of 9 transfers irreducible) at
integral precision 1e-12: Fock matrix, Sigma with the head, and vertex from the irreducible
transfers are the full ones, serially and over ranks.
"""
import copy
import functools
import os
import re
import shutil
import sys
import warnings
from unittest import mock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf.pbc import df, dft, gto, scf
from pyscf.pbc.tools import super_cell

import src.SingleReference.Periodic.pbc_scgw as pbc_scgw
import src.SingleReference.Periodic.pbc_scgw_sigma as pbc_scgw_sigma
import src.SingleReference.Periodic.pbc_scgw_vertex as pbc_scgw_vertex
from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import BOLTZMANN_HARTREE_PER_KELVIN, IR_EPS
from src.Base.numerics.numerics import Numerics
from src.Base.utils.grids.analytic_continuation import pade_eval_elementwise
from src.Base.utils.parallel.mpi_grid import current_comm, mpi_map
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.SingleReference.LinearResponse.casida import CasidaSolver
from src.SingleReference.Periodic.pbc_amplitudes import get_chi_a, get_chi_b_vertex, project_XpY
from src.SingleReference.Periodic.pbc_casida import build_rpa_matrices, build_static_W_all_Q
from src.SingleReference.Periodic.pbc_dlin import KPointDlinGWGammaInf
from src.SingleReference.Periodic.pbc_integrals import PBCDFIntegrals
from src.SingleReference.Periodic.pbc_occupations import transition_layout
from src.SingleReference.Periodic.pbc_scgw import (KPointDyson, galitskii_migdal_k,
                                                   hartree_fock_k, ir_pair, scgw_k)
from src.SingleReference.Periodic.pbc_scgw_sigma import (KPointDFScreening,
                                                         canonical_orthogonalization,
                                                         exchange_madelung, fock_matrix_k,
                                                         gw_self_energy_k,
                                                         inverse_dielectric_head,
                                                         orthonormal_frames,
                                                         reference_greens_function_k,
                                                         static_screening_k)
from src.SingleReference.Periodic.pbc_scgw_vertex import gw_gamma_inf_self_energy_k
from src.SingleReference.Periodic.pbc_self_energy import q_grid, solve_bse_all_q, solve_rpa_all_q
from src.SingleReference.Periodic.pbc_symmetry import KMeshSymmetry

BETA = 300.0
SI_LATTICE = np.array([[0.0, 2.715, 2.715], [2.715, 0.0, 2.715], [2.715, 2.715, 0.0]])


def numerics(**settings):
    return Numerics(pbc_scgw=dict({'beta': BETA}, **settings))


SETTINGS = numerics().pbc_scgw


def silicon(mesh):
    return gto.M(a=SI_LATTICE, atom='Si 0 0 0; Si 1.3575 1.3575 1.3575',
                 basis='gth-szv', pseudo='gth-pade', verbose=0), mesh


@pytest.fixture(scope='module')
def si_hf():
    cell, mesh = silicon([3, 1, 1])
    mf = scf.KRHF(cell, cell.make_kpts(mesh), exxdiv=None).density_fit()
    mf.conv_tol = 1e-11
    mf.kernel()
    return mf, KPointDFScreening(mf)


@pytest.fixture(scope='module')
def si_g0(si_hf):
    mf, scr = si_hf
    eps, C, occ = (np.asarray(mf.mo_energy), np.asarray(mf.mo_coeff),
                   np.asarray(mf.mo_occ))
    mu = 0.5 * (eps[occ > 1].max() + eps[occ < 1].min())
    grid = ir_pair(BETA, 3.0 * np.abs(eps - mu).max(), IR_EPS)
    return grid, mu, reference_greens_function_k(grid, eps, C, mu)


def test_without_screening_the_loop_is_hartree_fock(si_hf):
    mf, scr = si_hf
    with mock.patch.object(pbc_scgw, 'gw_self_energy_k',
                           lambda grid, screening, G, head=False: np.zeros_like(G)):
        res = scgw_k(mf, numerics=numerics(), screening=scr)
    assert res.converged
    assert abs(res.energy - mf.e_tot) < 1e-8
    assert abs(res.nelec - mf.cell.nelectron) < 1e-8


@pytest.mark.parametrize('exxdiv', ['ewald', None])
def test_fock_from_the_factors_is_pyscfs_get_jk(exxdiv):
    cell, mesh = silicon([3, 1, 1])
    mf = scf.KRHF(cell, cell.make_kpts(mesh), exxdiv=exxdiv).density_fit()
    nk, nao = len(mf.kpts), cell.nao_nr()
    rng = np.random.default_rng(7)
    X = rng.normal(size=(nk, nao, nao)) + 1j * rng.normal(size=(nk, nao, nao))
    dm = 0.05 * (X + X.conj().transpose(0, 2, 1))
    S, h = np.asarray(mf.get_ovlp()), np.asarray(mf.get_hcore())
    vj, vk = mf.get_jk(cell, 2.0 * dm, hermi=1, kpts=mf.kpts)
    ref = h + vj - 0.5 * vk
    chi = exchange_madelung(mf)
    assert (chi != 0.0) == (exxdiv == 'ewald')
    F = fock_matrix_k(KPointDFScreening(mf), h, S, dm, chi)
    assert np.abs(F - ref).max() < 1e-10

    def build(comm):
        return fock_matrix_k(KPointDFScreening(mf), h, S, dm, chi)

    for F_rank in run_simulated(build, 2):
        assert np.abs(F_rank - F).max() < 1e-13


def test_hartree_fock_over_ranks_is_pyscfs_krhf():
    cell, mesh = silicon([3, 1, 1])

    def mean_field():
        mf = scf.KRHF(cell, cell.make_kpts(mesh), exxdiv='ewald').density_fit()
        mf.conv_tol = 1e-11
        return mf

    ref = mean_field().run()

    def scf_over(comm):
        mf = mean_field()
        return hartree_fock_k(mf, KPointDFScreening(mf))

    for mf in [scf_over(None)] + run_simulated(scf_over, 3):
        assert mf.converged
        assert abs(mf.e_tot - ref.e_tot) < 1e-10
        assert np.abs(np.asarray(mf.mo_energy) - np.asarray(ref.mo_energy)).max() < 1e-7


@pytest.mark.parametrize('size', [1, 2])
def test_the_mean_field_gets_its_own_builder_back(size):
    """After `hartree_fock_k` a call of mf.get_jk on rank 0 alone would wait for the others for ever."""
    cell, mesh = silicon([2, 1, 1])

    def run(comm):
        mf = scf.KRHF(cell, cell.make_kpts(mesh)).density_fit()
        hartree_fock_k(mf, KPointDFScreening(mf))
        return 'get_jk' in vars(mf)

    assert run_simulated(run, size) == [False] * size


def test_an_scf_that_stops_on_rank_zero_stops_every_rank():
    cell, mesh = silicon([2, 1, 1])

    def run(comm):
        mf = scf.KRHF(cell, cell.make_kpts(mesh)).density_fit()
        screening = KPointDFScreening(mf)

        def kernel():
            mf.get_jk(cell, np.zeros((2, cell.nao_nr(), cell.nao_nr())))
            raise ArithmeticError('no such orbital')

        mf.kernel = kernel
        with pytest.raises((ArithmeticError, RuntimeError), match='no such orbital') as raised:
            hartree_fock_k(mf, screening)
        return raised.type

    assert run_simulated(run, 3) == [ArithmeticError, RuntimeError, RuntimeError]


PRUNE = 0.27      # overlap eigenvalue: one of 8 orbitals at every k of Si/szv 3x1x1


def _solve_pruned(mf, threshold):
    """`mf` solved in the eigenvectors of S above `threshold`, the pruning rule of pyscf's k-point
    SCF. Up to pyscf 2.12 the loop calls `_eigh(h, s)`; from 2.13 it takes one orthogonalizer per
    k-point from `check_linear_dependency`, for the eigensolver and for DIIS alike."""
    def orthogonalizer(s):
        e, v = np.linalg.eigh(s)
        return v[:, e > threshold] / np.sqrt(e[e > threshold])

    def eigh(h, s, overwrite=False, x=None):
        x = orthogonalizer(s) if x is None else x
        eps, c = np.linalg.eigh(x.conj().T @ h @ x)
        return eps, x @ c

    mf._eigh = eigh
    mf.check_linear_dependency = lambda s, verbose=None: [orthogonalizer(sk) for sk in s]
    mf.kernel()
    return mf


@pytest.fixture(scope='module')
def si_pruned():
    """pyscf's KRHF in the canonical orbitals of overlap eigenvalues > PRUNE,
    its spectrum padded with 1e30 Ha placeholders and zero coefficients: pyscf
    pads it from 2.13 on, before that it hands over a ragged one."""
    cell, mesh = silicon([3, 1, 1])
    mf = scf.KRHF(cell, cell.make_kpts(mesh), exxdiv=None).density_fit()
    mf.conv_tol = 1e-11
    _solve_pruned(mf, PRUNE)
    assert [np.sum(np.asarray(e) < 1e20) for e in mf.mo_energy] == [7, 7, 7]
    nao = cell.nao_nr()
    mf.mo_energy = np.array([np.pad(e, (0, nao - len(e)), constant_values=1e30)
                             for e in mf.mo_energy])
    mf.mo_coeff = np.array([np.pad(c, ((0, 0), (0, nao - c.shape[1])))
                            for c in mf.mo_coeff])
    mf.mo_occ = np.array([np.pad(f, (0, nao - len(f))) for f in mf.mo_occ])
    return mf


def test_a_reference_with_another_count_at_every_k_point():
    """The arrays of pyscf before 2.13, of different lengths, and those of later versions, padded
    with placeholders, are one reference."""
    cell, mesh = silicon([3, 1, 1])
    mf = scf.KRHF(cell, cell.make_kpts(mesh), exxdiv=None).density_fit()
    mf.conv_tol = 1e-11
    lowest = np.array([np.linalg.eigvalsh(s)[0] for s in np.asarray(mf.get_ovlp())])
    _solve_pruned(mf, 0.5 * (lowest.min() + lowest.max()))
    counts = [np.sum(np.asarray(e) < 1e20) for e in mf.mo_energy]
    assert len(set(counts)) == 2
    short, padded = copy.copy(mf), copy.copy(mf)
    nao = cell.nao_nr()
    short.mo_energy = [np.asarray(e)[:n] for e, n in zip(mf.mo_energy, counts)]
    short.mo_coeff = [np.asarray(c)[:, :n] for c, n in zip(mf.mo_coeff, counts)]
    short.mo_occ = [np.asarray(f)[:n] for f, n in zip(mf.mo_occ, counts)]
    padded.mo_energy = np.array([np.pad(e, (0, nao - len(e)), constant_values=1e30)
                                 for e in short.mo_energy])
    padded.mo_coeff = np.array([np.pad(c, ((0, 0), (0, nao - c.shape[1]))) for c in short.mo_coeff])
    padded.mo_occ = np.array([np.pad(f, (0, nao - len(f))) for f in short.mo_occ])
    energies = []
    for one in (short, padded):
        with pytest.warns(pbc_scgw.PeriodicScGWNotConverged, match='did not converge'):
            res = scgw_k(one, numerics=numerics(max_cycle=1))
        assert abs(res.nelec - cell.nelectron) < 1e-7
        energies.append(res.energy)
    assert abs(energies[0] - energies[1]) < 1e-10


def test_a_range_separated_functional_is_refused():
    cell, mesh = silicon([2, 1, 1])
    mf = dft.KRKS(cell, cell.make_kpts(mesh), xc='hse06').density_fit()
    with pytest.raises(NotImplementedError, match='range-separated'):
        hartree_fock_k(mf, KPointDFScreening(mf))


def test_without_screening_in_a_pruned_basis_is_its_hartree_fock(si_pruned):
    """Overlap directions below lindep_tol are dropped per k-point; the loop then lands on
    pyscf's KRHF solved in the same canonical orbitals."""
    mf, num = si_pruned, numerics(lindep_tol=PRUNE)
    with mock.patch.object(pbc_scgw, 'gw_self_energy_k',
                           lambda grid, screening, G, head=False: np.zeros_like(G)):
        res = scgw_k(mf, numerics=num)
    assert res.converged
    assert abs(res.energy - mf.e_tot) < 1e-8
    assert abs(res.nelec - mf.cell.nelectron) < 1e-8
    assert canonical_orthogonalization(res.ovlp[1], PRUNE).shape[1] == 7
    assert canonical_orthogonalization(res.ovlp[1], 1e-12).shape[1] == 8


def test_pruned_pair_space_without_vertex_is_gw(si_pruned):
    """The vertex's pair space is built on the kept orbitals alone (7 of 8 per
    k-point here); without the vertex it is still GW on the same G, in the
    space the Dyson equation sees."""
    mf = si_pruned
    S = np.asarray(mf.get_ovlp())
    eps, C = np.asarray(mf.mo_energy), np.asarray(mf.mo_coeff)
    mu = 0.5 * (eps[:, 3].max() + eps[:, 4].min())
    finite = eps[eps < 1e20]
    grid = ir_pair(BETA, 3.0 * np.abs(finite - mu).max(), IR_EPS)
    G0 = reference_greens_function_k(grid, np.where(eps < 1e20, eps, finite.max()),
                                     C, mu)
    scr = KPointDFScreening(mf, all_transfers=True,
                            numerics=numerics(lindep_tol=PRUNE))
    seen = []
    l0 = pbc_scgw_vertex.l0_sector

    def recording(T_m, G, G_minus, kQ):
        seen.append(G.shape[2])
        return l0(T_m, G, G_minus, kQ)

    frames = orthonormal_frames(S, PRUNE)
    with mock.patch.object(pbc_scgw_vertex, 'l0_sector', recording):
        pair = gw_gamma_inf_self_energy_k(grid, scr, G0, S, vertex=False)
    assert set(seen) == {7}
    gw = gw_self_energy_k(grid, scr, G0)
    for k, x in enumerate(frames):
        a = np.einsum('mp,tmn,nq->tpq', x.conj(), pair[k], x, optimize=True)
        b = np.einsum('mp,tmn,nq->tpq', x.conj(), gw[k], x, optimize=True)
        assert np.abs(a - b).max() < 1e-9


def test_one_cycle_returns_the_reference_and_its_self_energy(si_hf, si_g0):
    """max_cycle=1 is one-shot GW: the result pairs Sigma[G0] with G0 and its
    mu, the frame Sigma(iw_n) = Sigma(iw_n + mu) is continued in."""
    mf, scr = si_hf
    grid = si_g0[0]
    with pytest.warns(pbc_scgw.PeriodicScGWNotConverged, match='did not converge'):
        res = scgw_k(mf, numerics=numerics(max_cycle=1), grid=grid, screening=scr)
    assert [f['flag'] for f in res.numerical_flags] == ['pbc_scgw_unconverged']
    assert res.mu == res.history[0]['mu']
    G0 = reference_greens_function_k(grid, np.asarray(mf.mo_energy),
                                     np.asarray(mf.mo_coeff), res.mu)
    assert np.abs(res.G_tau - G0).max() < 1e-12
    assert np.abs(res.sigma_tau - gw_self_energy_k(grid, scr, G0)).max() < 1e-12


def test_first_cycle_is_the_sum_over_rpa_states(si_hf, si_g0):
    mf, scr = si_hf
    grid, mu, G0 = si_g0
    sigma = gw_self_energy_k(grid, scr, G0)
    for s in sigma:
        assert np.abs(s - s.conj().transpose(0, 2, 1)).max() < 1e-14

    cell = mf.cell
    eps, C = np.asarray(mf.mo_energy), np.asarray(mf.mo_coeff)
    dfi = PBCDFIntegrals.from_scf(cell, mf)
    eig = solve_rpa_all_q(dfi)
    nq, wq = q_grid(dfi)
    nk, nmo = eps.shape
    z = 1j * grid.iw['fermion'] + mu
    for kn in range(nk):
        s_mo = np.einsum('mp,wmn,np->wp', C[kn].conj(),
                         grid.to_matsubara(sigma[kn], 'fermion'), C[kn],
                         optimize=True)
        ref = np.zeros((len(z), nmo), dtype=complex)
        for q in range(nq):
            omega, X, Y = eig[q]
            chi = get_chi_a(dfi, q, project_XpY(dfi, dfi.kconserv_pair[q], X, Y), kn)
            km = dfi.kpoint_minus_q(q, kn)
            sign = np.where(np.arange(nmo) < dfi.nocc[km], 1.0, -1.0)
            den = (z[:, None, None] - eps[km][None, None, :]
                   + sign[None, None, :] * omega.real[None, :, None])
            ref += 2.0 * wq[q] / nk * np.einsum('Spm,wSm->wp', np.abs(chi) ** 2,
                                                 1.0 / den, optimize=True)
        assert np.abs(s_mo - ref).max() < 1e-8


def test_fixed_point_forgets_the_start():
    cell, mesh = silicon([2, 1, 1])
    kpts = cell.make_kpts(mesh)
    energies = []
    for mf in (scf.KRHF(cell, kpts, exxdiv=None).density_fit(),
               dft.KRKS(cell, kpts, xc='pbe', exxdiv=None).density_fit()):
        mf.conv_tol = 1e-11
        mf.kernel()
        res = scgw_k(mf, numerics=Numerics(pbc_scgw={'energy_tol': 1e-9, 'density_tol': 1e-7}))
        assert res.converged
        energies.append(res.energy)
    assert abs(energies[0] - energies[1]) < 1e-7


def test_ranks_hold_only_their_own_factors(si_hf, si_g0):
    mf, scr = si_hf
    grid, mu, G0 = si_g0
    serial = gw_self_energy_k(grid, scr, G0)

    def cycle(comm):
        own = KPointDFScreening(mf)
        held = [q for q in range(own.nkpts) if own.B[q] is not None]
        return held, gw_self_energy_k(grid, own, G0)

    held_all = []
    for held, sigma in run_simulated(cycle, 2):
        held_all += held
        assert np.abs(sigma - serial).max() < 1e-13
    assert sorted(held_all) == list(range(scr.nkpts))          # each q on one rank


def test_scgw_over_ranks_is_the_serial_run(si_hf):
    mf, _ = si_hf
    num = numerics(max_cycle=3)
    ref = scgw_k(mf, numerics=num)
    runs = run_simulated(lambda comm: scgw_k(mf, numerics=num), 2)
    for res in runs:
        assert abs(res.energy - ref.energy) < 1e-10
        assert np.abs(res.dm - ref.dm).max() < 1e-10


def test_the_record_says_that_the_head_is_that_of_a_stack():
    """Once, whether the run makes the screening or takes one made before, and not where a run without the head takes that one:
    layers of H2 9 Angstrom apart."""
    cell = gto.M(a=np.diag([3.6, 3.6, 9.0]), atom='H 0 0 0; H 0.74 0 0', basis='gth-szv', pseudo='gth-pade', verbose=0)
    mf = scf.KRHF(cell, cell.make_kpts([2, 2, 2])).density_fit()
    mf.kernel()
    num = numerics(max_cycle=1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        made = KPointDFScreening(mf, head=True, numerics=num)
        assert [entry['flag'] for entry in made.head_flags] == ['pbc_head_vacuum']
        for head, screening in ((True, None), (True, made), (False, made)):
            res = scgw_k(mf, head=head, screening=screening, numerics=num)
            assert [entry['flag'] for entry in res.numerical_flags].count('pbc_head_vacuum') == int(head)


def test_both_band_edges_come_from_one_continuation(si_hf):
    mf, scr = si_hf
    res = scgw_k(mf, numerics=numerics(max_cycle=2), screening=scr)
    vb, cb = res.band_edges()
    for k in range(len(res.kpts)):
        assert res.band_peaks(k, 'occupied')[0][0] == vb[k]
        assert res.band_peaks(k, 'virtual')[0][0] == cb[k]
    for edges in run_simulated(
            lambda comm: res.band_edges(map_fn=functools.partial(mpi_map, comm=comm)), 3):
        assert np.array_equal(edges[0], vb) and np.array_equal(edges[1], cb)
    assert res.band_gap(edges=(vb, cb)) == res.band_gap()


def test_band_edges_solve_the_quasiparticle_equation(si_hf):
    """At a band edge w the lowest-|.| eigenvalue of w - F - Sigma(w), Sigma from the same Pade
    fit, is zero: the peak search finds the pole of G."""
    mf, scr = si_hf
    res = scgw_k(mf, numerics=numerics(max_cycle=2), screening=scr)
    for k, edges in enumerate(zip(*res.band_edges())):
        e, Z, A = res.continued(k)
        for w in edges:
            sigma = pade_eval_elementwise(w, Z, A)
            assert np.abs(np.linalg.eigvals(w * np.eye(len(e)) - np.diag(e) - sigma)).min() < 1e-5


def two_bands(fock, mu=0.0):
    """The result of a crystal with the diagonal Fock matrices `fock` and no self-energy."""
    grid = ir_pair(BETA, 2.0, IR_EPS)
    fock = np.array([np.diag(e) for e in fock], dtype=complex)
    zero = np.zeros((len(fock), grid.ntau) + fock.shape[1:], dtype=complex)
    dm = np.stack([np.diag((np.diag(f).real < mu).astype(complex)) for f in fock])
    return pbc_scgw.KPointScGWResult(
        energy=0.0, e_corr=0.0, e_hf_like=0.0, mu=mu, dm=dm, fock=fock, G_tau=zero, sigma_tau=zero,
        grid=grid, ovlp=np.stack([np.eye(fock.shape[1], dtype=complex)] * len(fock)),
        kpts=np.zeros((len(fock), 3)), settings=SETTINGS, converged=True)


def test_a_k_point_without_a_band_on_one_side_has_no_edge_there():
    vb, cb = two_bands([[-0.3, 0.4], [0.1, 0.5], [-0.6, -0.5]]).band_edges()
    assert np.abs(vb[[0, 2]] - [-0.3, -0.5]).max() < 1e-4 and np.isnan(vb[1])
    assert np.abs(cb[:2] - [0.4, 0.1]).max() < 1e-4 and np.isnan(cb[2])


def test_a_metal_has_no_gap():
    """Also where every k-point has a band on both sides of mu: the bands below it differ in
    number."""
    assert np.isnan(two_bands([[-0.3, 0.4], [0.1, 0.5]]).band_gap()).all()
    assert np.isnan(two_bands([[-0.3, 0.2, 0.4], [-0.3, -0.1, 0.4]]).band_gap()).all()
    gap = two_bands([[-0.3, 0.4], [-0.2, 0.5]]).band_gap()
    assert np.abs(np.array(gap) - [0.6, 0.7]).max() < 1e-4


@pytest.mark.parametrize('poles, edges, words', [
    pytest.param([(1.0, -0.5), (1.0, -0.3), (1.0, 0.4)], (-0.3, 0.4), None, id='plain'),
    pytest.param([(1.0, -0.5), (-0.8, -0.3), (1.0, 0.4)], (-0.5, 0.4), 'the occupied band edge .* negative peak', id='dip'),
    pytest.param([(1.0, -0.5), (0.06, 0.1), (0.94, 0.4)], (-0.5, 0.1), 'unoccupied band edge .* weight of 0.0', id='weak')])
def test_a_doubtful_band_edge_is_flagged(monkeypatch, poles, edges, words):
    """The continued G has the given poles (weight, energy): a dip where the edge should be, and a peak of little weight in
    the gap. The edges are what they were."""
    monkeypatch.setattr(pbc_scgw, 'trace_Greal_from_pade',
                        lambda w, Z, A, F, eta: sum(z / (w - e + 1j * eta) for z, e in poles))
    res, flags = two_bands([[-0.5, 0.4]]), []
    with collecting(flags), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        vb, cb = res.band_edges()
    assert abs(vb[0] - edges[0]) < 1e-4 and abs(cb[0] - edges[1]) < 1e-4
    assert [f['flag'] for f in flags] == ([] if words is None else ['pbc_scgw_edge_doubtful'])
    assert [w.category for w in caught] == [pbc_scgw.PeriodicBandEdgeDoubtful] * len(flags)
    assert words is None or re.search(words, flags[0]['message'])


def test_a_metal_keeps_its_electron_count():
    a = 4.225
    cell = gto.M(a=np.array([[-a / 2, a / 2, a / 2], [a / 2, -a / 2, a / 2],
                             [a / 2, a / 2, -a / 2]]),
                 atom='Na 0 0 0', basis='gth-szv', pseudo='gth-pade', verbose=0)
    kT = 1000.0 * BOLTZMANN_HARTREE_PER_KELVIN
    mf = dft.KRKS(cell, cell.make_kpts([3, 1, 1]), xc='pbe').density_fit()
    mf = scf.addons.smearing_(mf, sigma=kT, method='fermi')
    mf.conv_tol = 1e-11
    mf.kernel()
    occ = np.asarray(mf.mo_occ)
    assert np.any((occ > 1e-3) & (occ < 2 - 1e-3))          # a Fermi surface
    res = scgw_k(mf, numerics=numerics(beta=1.0 / kT, energy_tol=1e-8))
    assert res.converged
    assert abs(res.nelec - cell.nelectron) < 1e-7
    edges = res.band_edges()
    assert np.shape(edges) == (2, 3) and np.isnan(res.band_gap(edges)).all()


def test_ranks_reproduce_the_serial_cycle(si_hf, si_g0):
    mf, scr = si_hf
    grid, mu, G0 = si_g0
    serial = gw_self_energy_k(grid, scr, G0)
    S = np.asarray(mf.get_ovlp())
    F = np.asarray(mf.get_fock())
    G1, mu1 = KPointDyson(grid, S, mf.cell.nelectron, SETTINGS).solve(F, serial, mu)

    def cycle(comm):
        sigma = gw_self_energy_k(grid, scr, G0)
        return sigma, KPointDyson(grid, S, mf.cell.nelectron, SETTINGS).solve(F, sigma, mu)

    for sigma, (G, m) in run_simulated(cycle, 3):
        assert np.abs(sigma - serial).max() < 1e-13
        assert np.abs(G - G1).max() < 1e-12
        assert abs(m - mu1) < 1e-11


def _turned_frames(S, lindep_tol):
    """`canonical_orthogonalization` with every degenerate level turned on the ranks past 0."""
    e, v = np.linalg.eigh(S)
    comm = current_comm()
    if comm is not None and comm.Get_rank() > 0:
        for g in np.split(np.arange(len(e)), np.flatnonzero(np.diff(e) > 1e-9) + 1):
            v[:, g] = v[:, g] @ np.linalg.qr(np.random.default_rng(len(g)).normal(
                size=(len(g), len(g))))[0]
    keep = e > lindep_tol
    return v[:, keep] / np.sqrt(e[keep])


def test_the_orbitals_of_two_ranks_do_not_meet(si_hf, si_g0, monkeypatch):
    mf, _ = si_hf
    grid, _, G0 = si_g0
    S = np.asarray(mf.get_ovlp())
    assert np.diff(np.linalg.eigvalsh(S[0])).min() < 1e-9          # a degenerate level at Gamma
    for module in (pbc_scgw_sigma, pbc_scgw):
        monkeypatch.setattr(module, 'canonical_orthogonalization', _turned_frames)

    def run(comm):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')                        # three cycles do not converge
            res = scgw_k(mf, numerics=numerics(max_cycle=3))
        vertex = gw_gamma_inf_self_energy_k(grid, KPointDFScreening(mf, all_transfers=True), G0, S)
        return res.energy, res.dm, vertex

    energy, dm, vertex = run(None)
    for got in run_simulated(run, 2):
        assert abs(got[0] - energy) < 1e-10
        assert np.abs(got[1] - dm).max() < 1e-10
        assert np.abs(got[2] - vertex).max() < 1e-10


def test_the_auxiliary_functions_of_two_ranks_do_not_meet(si_hf, si_g0):
    """Rank 1 holds the same fit over other auxiliary functions: turned at every transfer, and one
    more of them, as an eigenvalue decomposition of the metric may return them."""
    mf, _ = si_hf
    grid, _, G0 = si_g0
    S = np.asarray(mf.get_ovlp())

    def build(comm):
        scr = KPointDFScreening(mf, all_transfers=True)
        if comm is not None and comm.Get_rank() == 1:
            rng = np.random.default_rng(3)
            for q, B in enumerate(scr.B):
                n = B.shape[1]
                U = np.linalg.qr(rng.normal(size=(n + 1, n)) + 1j * rng.normal(size=(n + 1, n)))[0]
                scr.B[q] = np.einsum('PQ,kQmn->kPmn', U, B, optimize=True)
        return gw_self_energy_k(grid, scr, G0), gw_gamma_inf_self_energy_k(grid, scr, G0, S)

    gw, vertex = build(None)
    for got in run_simulated(build, 2):
        assert np.abs(got[0] - gw).max() < 1e-10            # both fits are the same one
        assert np.abs(got[1] - vertex).max() < 1e-10


def test_pair_space_without_vertex_is_gw(si_hf, si_g0):
    mf, scr = si_hf
    grid, mu, G0 = si_g0
    pair = gw_gamma_inf_self_energy_k(grid, scr, G0, np.asarray(mf.get_ovlp()),
                                      vertex=False)
    assert np.abs(pair - gw_self_energy_k(grid, scr, G0)).max() < 1e-9


def test_vertex_folds_onto_the_supercell():
    prim, mesh = silicon([3, 1, 1])
    energies = []
    for cell, kmesh, ncell in ((prim, mesh, 1),
                               (super_cell(prim, mesh), [1, 1, 1], 3)):
        mf = scf.KRHF(cell, cell.make_kpts(kmesh), exxdiv=None).density_fit()
        mf.conv_tol = 1e-12
        mf.kernel()
        eps, C, occ = (np.asarray(mf.mo_energy), np.asarray(mf.mo_coeff),
                       np.asarray(mf.mo_occ))
        mu = 0.5 * (eps[occ > 1].max() + eps[occ < 1].min())
        grid = ir_pair(BETA, 2.0, IR_EPS)
        G0 = reference_greens_function_k(grid, eps, C, mu)
        sigma = gw_gamma_inf_self_energy_k(grid, KPointDFScreening(mf), G0,
                                           np.asarray(mf.get_ovlp()))
        zero = np.zeros_like(G0[:, 0])
        energies.append(galitskii_migdal_k(grid, cell, zero, zero, zero, G0, sigma)[1] / ncell)
    assert abs(energies[0] - energies[1]) < 5e-8


def test_vertex_sectors_over_ranks_are_the_serial_result(si_hf, si_g0):
    mf, scr = si_hf
    grid, mu, G0 = si_g0
    S = np.asarray(mf.get_ovlp())
    serial = gw_gamma_inf_self_energy_k(grid, scr, G0, S)
    # 5 ranks on 3 sectors: the frequencies of one sector land on two ranks
    for sigma in run_simulated(
            lambda comm: gw_gamma_inf_self_energy_k(grid, scr, G0, S), 5):
        assert np.abs(sigma - serial).max() < 1e-12


def test_vertex_is_the_casida_route_at_the_mean_field(si_hf, si_g0):
    mf, scr = si_hf
    grid, mu, G0 = si_g0
    sigma = gw_gamma_inf_self_energy_k(grid, scr, G0, np.asarray(mf.get_ovlp()))
    eps, C = np.asarray(mf.mo_energy), np.asarray(mf.mo_coeff)
    dfi = PBCDFIntegrals.from_scf(mf.cell, mf)
    W_all = build_static_W_all_Q(dfi)
    eig = solve_bse_all_q(dfi, W_all, mo_energy=dfi.mo_energy)
    nq, wq = q_grid(dfi)
    nk, nmo = eps.shape
    z = 1j * grid.iw['fermion'] + mu
    for kn in range(nk):
        s_mo = np.einsum('mp,wmn,np->wp', C[kn].conj(),
                         grid.to_matsubara(sigma[kn], 'fermion'), C[kn],
                         optimize=True)
        ref = np.zeros((len(z), nmo), dtype=complex)
        for q in range(nq):
            omega, X, Y = eig[q]
            a = get_chi_a(dfi, q, project_XpY(dfi, dfi.kconserv_pair[q], X, Y), kn)
            b = sum(get_chi_b_vertex(dfi, q, W_all, X, Y, kn)).transpose(0, 2, 1)
            km = dfi.kpoint_minus_q(q, kn)
            sign = np.where(np.arange(nmo) < dfi.nocc[km], 1.0, -1.0)
            den = (z[:, None, None, None] - eps[km][None, None, None, :]
                   + sign * omega.real[None, :, None, None])
            ref += 2.0 * wq[q] / nk * np.einsum(
                'Snm,wSnm->wn', np.real(np.conj(a) * (a - 0.5 * b)), 1.0 / den,
                optimize=True)
        assert np.abs(s_mo - ref).max() < 1e-8


def test_vertex_with_the_head_is_the_casida_route_with_the_head():
    """The head of W0 in the exchange kernel and in the closing vertex, on a mesh where q and -q
    differ. The Casida route takes it as an auxiliary function of zero transfer."""
    cell, mesh = silicon([3, 1, 1])
    mf = scf.KRHF(cell, cell.make_kpts(mesh)).density_fit()
    mf.conv_tol = 1e-12
    mf.kernel()
    calc = KPointDlinGWGammaInf(mf, head=True)
    eps, C, nocc = calc.start.mo_energy, calc.start.mo_coeff, calc.dfints.nocc
    mu = 0.5 * (max(e[n - 1] for e, n in zip(eps, nocc)) + min(e[n] for e, n in zip(eps, nocc)))
    grid = ir_pair(BETA, 3.0 * np.abs(eps - mu).max(), IR_EPS)
    G0 = reference_greens_function_k(grid, eps, C, mu)
    scr = KPointDFScreening(mf, head=True, all_transfers=True)
    S = np.asarray(mf.get_ovlp())
    sigma = gw_gamma_inf_self_energy_k(grid, scr, G0, S, head=True)
    bare = gw_gamma_inf_self_energy_k(grid, scr, G0, S)
    assert abs(static_screening_k(grid, scr, G0, head=True)[1]
               - calc.head.madelung * calc.eps_inverse) < 1e-8
    z = 1j * grid.iw['fermion'] + mu
    for k in range(len(eps)):
        w, ca, al = calc.poles(k, np.eye(calc.dfints.nmo))
        ref = np.stack([(al / (x - w[:, None])).T @ ca.conj()
                        + (ca / (x - w[:, None])).T @ al.conj() for x in z])
        got, without = (np.einsum('mp,wmn,nq->wpq', C[k].conj(),
                                  grid.to_matsubara(s[k], 'fermion'), C[k], optimize=True)
                        for s in (sigma, bare))
        print(f'k {k}: head {np.abs(got - without).max():.1e}, error {np.abs(got - ref).max():.1e}')
        assert np.abs(got - without).max() > 1e-4
        assert np.abs(got - ref).max() < 1e-7


@pytest.fixture(scope='module')
def si_211():
    cell, mesh = silicon([2, 1, 1])
    mf = scf.KRHF(cell, cell.make_kpts(mesh), exxdiv=None).density_fit()
    mf.conv_tol = 1e-11
    mf.kernel()
    return mf


NESTED = {'energy_tol': 1e-9, 'density_tol': 1e-7, 'correction_tol': 1e-7}


def test_nested_vertex_ends_at_its_own_self_energy(si_211):
    """Sigma of the result is Sigma^GWGammaInf[G] of its own G, and its start is plain scGW."""
    res = scgw_k(si_211, vertex=True, numerics=numerics(**NESTED))
    gw = scgw_k(si_211, numerics=numerics(**NESTED))
    assert res.converged and gw.converged and not res.numerical_flags
    assert abs(res.scgw.energy - gw.energy) < 1e-10
    assert len(res.builds) > 1 and abs(res.energy - gw.energy) > 1e-4
    screening = KPointDFScreening(si_211, all_transfers=True)
    full = gw_gamma_inf_self_energy_k(res.grid, screening, res.G_tau, res.ovlp)
    assert np.abs(full - res.sigma_tau).max() < 1e-6


def test_vertex_run_resumes_from_its_checkpoint(si_211, tmp_path):
    whole = scgw_k(si_211, vertex=True, numerics=numerics(**NESTED))
    cut = str(tmp_path / 'cut.npz')
    with pytest.warns(pbc_scgw.PeriodicScGWNotConverged, match='did not settle'):
        scgw_k(si_211, vertex=True, checkpoint=cut, numerics=numerics(**NESTED, max_builds=2))
    resumed = scgw_k(si_211, vertex=True, checkpoint=cut, numerics=numerics(**NESTED))
    assert resumed.converged and len(resumed.builds) == len(whole.builds)
    assert abs(resumed.energy - whole.energy) < 1e-10
    assert np.abs(resumed.dm - whole.dm).max() < 1e-10
    assert abs(resumed.scgw.energy - whole.scgw.energy) < 1e-12
    with pytest.raises(ValueError, match='beta'):
        scgw_k(si_211, vertex=True, checkpoint=cut, numerics=numerics(beta=2 * BETA))
    with pytest.raises(ValueError, match='vertex=True'):
        scgw_k(si_211, checkpoint=cut, numerics=numerics())


@pytest.fixture(scope='module')
def si_checkpoint(si_211, tmp_path_factory):
    path = str(tmp_path_factory.mktemp('scgw') / 'one_build.npz')
    with pytest.warns(pbc_scgw.PeriodicScGWNotConverged, match='did not settle'):
        res = scgw_k(si_211, vertex=True, checkpoint=path, numerics=numerics(**NESTED, max_builds=1))
    return path, res


def _another_hamiltonian(mf, change):
    """The orbitals of `mf` with one part of its Hamiltonian exchanged."""
    other = copy.copy(mf)
    if change == 'core Hamiltonian':
        h = 1.001 * np.asarray(mf.get_hcore())
        other.get_hcore = lambda *args, **kwargs: h
    elif change == 'electron number':
        other.cell = mf.cell.copy()
        other.cell.charge = 2
        assert other.cell.nelectron == mf.cell.nelectron - 2
    elif change == 'exxdiv':
        other.exxdiv = 'ewald'
    else:
        other.with_df = df.GDF(mf.cell, mf.kpts)
        other.with_df.auxbasis = {'Si': [[0, [0.8, 1.0]], [0, [0.3, 1.0]], [1, [0.4, 1.0]]]}
    return other


@pytest.mark.parametrize('change', ['core Hamiltonian', 'electron number', 'exxdiv', 'auxiliary basis'])
def test_a_checkpoint_of_another_hamiltonian_is_refused(si_211, si_checkpoint, change):
    message = 'electrons per cell' if change == 'electron number' else 'another Hamiltonian'
    with pytest.raises(ValueError, match=message):
        scgw_k(_another_hamiltonian(si_211, change), vertex=True, checkpoint=si_checkpoint[0],
               numerics=numerics(**NESTED, max_builds=1))


def test_a_checkpoint_serves_another_mean_field_of_its_hamiltonian(si_211, si_checkpoint, tmp_path):
    path, res = si_checkpoint
    own = str(tmp_path / 'own.npz')
    shutil.copy(path, own)
    mf = dft.KRKS(si_211.cell, si_211.kpts, xc='pbe', exxdiv=None).density_fit()
    mf.kernel()
    with pytest.warns(pbc_scgw.PeriodicScGWNotConverged, match='did not settle'):
        again = scgw_k(mf, vertex=True, checkpoint=own, numerics=numerics(**NESTED, max_builds=1))
    assert abs(again.energy - res.energy) < 1e-8
    assert np.abs(again.dm - res.dm).max() < 1e-7


@pytest.mark.parametrize('change', ['head', 'lindep_tol'])
def test_a_checkpoint_of_another_setting_is_refused(si_211, si_checkpoint, change):
    """Its scGW start, returned as `scgw`, would be that of the other setting."""
    mf, head, settings = si_211, False, {'lindep_tol': 1e-3}
    if change == 'head':
        mf, head, settings = copy.copy(si_211), True, {}
        mf.exxdiv = 'ewald'                 # the head needs it; the head is compared first
    with pytest.raises(ValueError, match=change + '='):
        scgw_k(mf, vertex=True, head=head, checkpoint=si_checkpoint[0],
               numerics=numerics(**NESTED, max_builds=1, **settings))


@pytest.mark.parametrize('builds', [0, 1])
def test_a_scgw_cycle_that_had_not_converged_goes_on(si_211, tmp_path, monkeypatch, builds):
    """Cut off before the first vertex build, and after it."""
    path = str(tmp_path / 'short.npz')

    def stop(*args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch, warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if builds == 0:
            patch.setattr(pbc_scgw, 'gw_gamma_inf_self_energy_k', stop)
        try:
            short = scgw_k(si_211, vertex=True, checkpoint=path,
                           numerics=numerics(**NESTED, max_cycle=2, max_builds=1))
            assert builds == 1 and not short.scgw.converged
        except KeyboardInterrupt:
            assert builds == 0
    gw = scgw_k(si_211, numerics=numerics(**NESTED))
    with pytest.warns(pbc_scgw.PeriodicScGWNotConverged, match='did not settle'):
        resumed = scgw_k(si_211, vertex=True, checkpoint=path,
                         numerics=numerics(**NESTED, max_builds=1))
    assert gw.converged and resumed.scgw.converged
    assert abs(resumed.scgw.energy - gw.energy) < 1e-7


def test_a_scgw_cycle_converged_to_looser_tolerances_goes_on(si_211, tmp_path):
    path = str(tmp_path / 'loose.npz')
    loose = dict(NESTED, energy_tol=1e-2, density_tol=1e-1)
    with pytest.warns(pbc_scgw.PeriodicScGWNotConverged, match='did not settle'):
        first = scgw_k(si_211, vertex=True, checkpoint=path, numerics=numerics(**loose, max_builds=1))
    gw = scgw_k(si_211, numerics=numerics(**NESTED))
    assert first.scgw.converged and abs(first.scgw.energy - gw.energy) > 1e-7
    with pytest.warns(pbc_scgw.PeriodicScGWNotConverged, match='did not settle'):
        resumed = scgw_k(si_211, vertex=True, checkpoint=path,
                         numerics=numerics(**NESTED, max_builds=1))
    assert gw.converged and resumed.scgw.converged
    assert abs(resumed.scgw.energy - gw.energy) < 1e-7


@pytest.mark.parametrize('change', ['larger', 'missing'])
@pytest.mark.parametrize('name', ['energy_tol', 'density_tol', 'count_tol', 'ir_eps', 'converged'])
def test_a_stored_start_stands_only_if_it_says_it_is_as_accurate(si_211, si_checkpoint, tmp_path, name, change):
    """The entries of a checkpoint changed one at a time: as written the start is taken as it is,
    with no GW cycle of its own."""
    path, res = si_checkpoint
    settings, own = numerics(**NESTED, max_builds=1), str(tmp_path / 'own.npz')
    with np.load(path) as f:
        held = {key: f[key] for key in f.files}

    def cycles():
        np.savez(own, **held)
        with pytest.warns(pbc_scgw.PeriodicScGWNotConverged, match='did not settle'):
            start = scgw_k(si_211, vertex=True, checkpoint=own, numerics=settings).scgw
        assert start.converged and abs(start.energy - res.scgw.energy) < 1e-7
        return len(start.history)

    entry = held.pop('start_' + name)
    if change == 'larger' and name == 'converged':
        held['start_converged'] = False
    elif change == 'larger':
        assert float(entry) == getattr(settings.pbc_scgw, name)
        held['start_' + name] = 10 * entry
    assert cycles() > 1
    held['start_' + name] = entry
    assert cycles() == 0


def test_a_stored_correction_of_a_less_accurate_run_is_built_again(si_211, tmp_path):
    """A settled run resumes to the same builds; where the file names a larger ir_eps, the last correction is a first guess.
    The first new build then changes it by less than correction_tol; without a guess that change is infinite. How many more
    builds follow is left open: the GW cycle ends within a few energy_tol of its fixed point, and the energies of two builds
    have to agree to energy_tol. They are fewer than from the start."""
    path, own = str(tmp_path / 'whole.npz'), str(tmp_path / 'own.npz')
    whole = scgw_k(si_211, vertex=True, checkpoint=path, numerics=numerics(**NESTED))
    assert whole.converged
    with np.load(path) as f:
        held = {key: f[key] for key in f.files}
    for factor in (1, 10):
        np.savez(own, **dict(held, start_ir_eps=factor * held['start_ir_eps']))
        again = scgw_k(si_211, vertex=True, checkpoint=own, numerics=numerics(**NESTED))
        new = again.builds[len(whole.builds):]
        print(f'ir_eps x {factor}: {len(new)} new builds after {len(whole.builds)}, changes {[b["change"] for b in new]}, '
              f'energy {again.energy - whole.energy:.1e} Ha')
        assert again.converged and abs(again.energy - whole.energy) < 1e-8
        if factor == 1:
            assert not new
        else:
            assert 0 < len(new) < len(whole.builds) and new[0]['change'] < NESTED['correction_tol']


def test_a_correction_of_another_route_at_the_cap_is_said_not_to_be_built_again(si_211, si_checkpoint, tmp_path, monkeypatch):
    """The file holds as many builds as the run allows: no further one is made, and the message names the reason and the way out.
    With one more allowed the correction is built. A run with the settings of the file says what the first one said."""
    path, res = si_checkpoint
    own = str(tmp_path / 'own.npz')
    shutil.copy(path, own)
    used = numerics().pbc_scgw.vertex_solver
    other = dict(NESTED, vertex_solver='tau' if used == 'dense' else 'dense')

    def said(result):
        message, = [entry['message'] for entry in result.numerical_flags if entry['flag'] == 'pbc_scgw_vertex_unconverged']
        return message

    assert 'no earlier correction' in said(res) and 'inf' not in said(res)

    class Built(Exception):
        pass

    def built(*args, **kwargs):
        raise Built

    monkeypatch.setattr(pbc_scgw, 'gw_gamma_inf_self_energy_k', built)
    with pytest.warns(pbc_scgw.PeriodicScGWNotConverged, match='NOT built again'):
        kept = scgw_k(si_211, vertex=True, checkpoint=own, numerics=numerics(**other, max_builds=1))
    message = said(kept)
    assert 'Raise max_builds' in message and own in message and 'inf' not in message.replace(own, '')
    assert not kept.converged and len(kept.builds) == 1 and np.array_equal(kept.correction, res.correction)
    with pytest.raises(Built):
        scgw_k(si_211, vertex=True, checkpoint=own, numerics=numerics(**other, max_builds=2))
    shutil.copy(path, own)
    with pytest.warns(pbc_scgw.PeriodicScGWNotConverged, match='did not settle'):
        same = scgw_k(si_211, vertex=True, checkpoint=own, numerics=numerics(**NESTED, max_builds=1))
    assert 'NOT built again' not in said(same) and said(same) == said(res)


@pytest.mark.parametrize('name, value, head', [('head_shells', 1, True), ('lindep_tol', 1e-3, False)])
def test_a_screening_of_another_setting_is_refused(si_211, name, value, head):
    mf = copy.copy(si_211)
    mf.exxdiv = 'ewald'
    screening = KPointDFScreening(mf, head=head)
    with pytest.raises(ValueError, match=name):
        scgw_k(mf, head=head, screening=screening, numerics=numerics(**{name: value}))


def test_a_grid_of_another_temperature_is_refused(si_211):
    """Its result and its checkpoint would name the temperature of the settings."""
    with pytest.raises(ValueError, match='beta'):
        scgw_k(si_211, grid=ir_pair(2 * BETA, 4.0, IR_EPS), numerics=numerics())


@pytest.mark.parametrize('change', ['geometry', 'k-mesh'])
def test_a_screening_of_another_crystal_is_refused(si_211, change):
    cell, kpts = si_211.cell, si_211.kpts
    if change == 'geometry':
        cell = gto.M(a=SI_LATTICE, atom='Si 0 0 0; Si 1.3575 1.3575 1.3775', basis='gth-szv', pseudo='gth-pade', verbose=0)
    else:
        kpts = cell.make_kpts([1, 2, 1])
    with pytest.raises(ValueError, match='another cell, basis or k-mesh'):
        scgw_k(si_211, screening=KPointDFScreening(scf.KRHF(cell, kpts).density_fit()), numerics=numerics())


def test_a_vertex_without_every_transfer_is_refused_before_the_cycle(monkeypatch):
    cell = silicon(None)[0]
    mf = scf.KRHF(cell, cell.make_kpts([3, 1, 1]), exxdiv=None).density_fit()
    mf.kernel()
    screening = KPointDFScreening(mf, symmetry=KMeshSymmetry(cell, mf.kpts))
    assert len(screening.owned) < 3
    monkeypatch.setattr(pbc_scgw, 'gw_self_energy_k', mock.Mock(side_effect=AssertionError('a cycle began')))
    with pytest.raises(ValueError, match='every transfer'):
        scgw_k(mf, vertex=True, screening=screening, numerics=numerics())


@pytest.mark.parametrize('vertex', [False, True])
def test_the_head_needs_that_of_the_exchange(si_211, vertex):
    with pytest.raises(ValueError, match='exxdiv'):
        scgw_k(si_211, vertex=vertex, head=True, numerics=numerics())


def test_a_run_without_the_head_is_flagged(si_211):
    """And its gap is too large by about chi (1 - eps^-1_00), with eps^-1_00 of the run with the head."""
    mf = scf.KRHF(si_211.cell, si_211.kpts).density_fit()
    mf.conv_tol = 1e-11
    mf.kernel()
    names, gaps = [], []
    for head in (False, True):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            res = scgw_k(mf, head=head, numerics=numerics(max_cycle=1))
        names.append([f['flag'] for f in res.numerical_flags])
        gaps.append(res.band_gap()[1])
    assert names == [['pbc_scgw_no_head', 'pbc_scgw_unconverged'], ['pbc_scgw_unconverged']]
    size = exchange_madelung(mf) * (1.0 - res.history[-1]['head_static'])
    print(f'direct gap {gaps[0]:.4f} and {gaps[1]:.4f} Ha, chi (1 - eps^-1) {size:.4f} Ha')
    assert 0.5 * size < gaps[0] - gaps[1] < 1.5 * size


@pytest.mark.parametrize('beta, omega_max', [(1000.0, 1.5), (1000.0, 2.0), (1000.0, 3.0), (300.0, 1.5), (300.0, 4.0)])
def test_poles_come_back_from_the_matsubara_points(beta, omega_max):
    """One pole of G and of W, exact at iw_n, fitted back to tau and to the density at beta^-, the
    fit that sets the electron count of every Dyson step. The bar on G is the count tolerance of
    the cycle shared by the 8 electrons of a silicon cell: above it mu moves at every step. The
    points of `default_matsubara_sampling` miss it on each of these grids."""
    grid = ir_pair(beta, omega_max, IR_EPS)
    tau, x = grid.tau[:, None], omega_max * np.concatenate([-np.geomspace(0.02, 0.95, 12),
                                                            np.geomspace(0.02, 0.95, 12)])
    iw = 1j * grid.iw['fermion'][:, None]
    occupied = np.where(x > 0, np.exp(-beta * np.abs(x)), 1.0) / (1.0 + np.exp(-beta * np.abs(x)))
    G = np.where(x > 0, -np.exp(-np.abs(x) * tau), -np.exp(-np.abs(x) * (beta - tau))) \
        / (1.0 + np.exp(-beta * np.abs(x)))
    got = grid.to_tau(1.0 / (iw - x), 'fermion')
    y, nu = x[x > 0], grid.iw['boson'][:, None]
    W = (np.exp(-y * tau) + np.exp(-y * (beta - tau))) / (1.0 - np.exp(-beta * y))
    got_w = grid.to_tau((2.0 * y / (nu ** 2 + y ** 2)).astype(complex), 'boson')
    errors = [np.abs(got - G).max(), np.abs(-grid.at_beta(got) - occupied).max(),
              np.abs(got_w - W).max()]
    print(f'beta {beta:g} omega_max {omega_max:g}: {grid}, G {errors[0]:.1e}, density '
          f'{errors[1]:.1e}, W {errors[2]:.1e}')
    assert max(errors[:2]) < SETTINGS.count_tol / 8
    assert errors[2] < 1e-8


def test_correlation_energy_is_the_convolution_of_any_two_functions_of_the_basis():
    """(1/beta) sum_n Sigma G against the tau integral by a finer rule, for functions that use
    every basis function alike: their product lies outside the basis, as it does in a cycle.
    The basis functions are polynomials on the panels of the basis and may jump between them, the
    last ones most (rounding of the SVD over the singular value), so the rule has these panels."""
    grid = ir_pair(BETA, 2.0, IR_EPS)
    rng = np.random.default_rng(11)
    basis = grid.basis['fermion']
    u = basis.u_at(2.0 * grid.tau / BETA - 1.0)
    sigma, G = (rng.standard_normal(basis.size) @ u for _ in range(2))
    edges = 0.5 * BETA * (np.append(basis._xc - basis._xh, 1.0) + 1.0)
    x, w = np.polynomial.legendre.leggauss(24)
    width = 0.5 * np.diff(edges)[:, None]
    t, w = (edges[:-1, None] + width * (x + 1.0)).ravel(), (width * w).ravel()
    parts = (grid.tau_map(BETA - t, 'fermion') @ sigma) * (grid.tau_map(t, 'fermion') @ G)
    cell, zero = mock.Mock(energy_nuc=lambda: 0.0), np.zeros((1, 1, 1))
    got = galitskii_migdal_k(grid, cell, zero, zero, zero, G[None, :, None, None],
                             sigma[None, :, None, None])[1]
    print(f'sum {got:.10f}, integral {-w @ parts:.10f}')
    assert abs(got + w @ parts) < 1e-9 * (w @ np.abs(parts))


def test_values_at_other_tau_points_come_back():
    grid = ir_pair(BETA, 2.0, IR_EPS)
    e = np.array([-0.4, 0.3, 1.1])

    def decay(tau):
        return np.stack([-np.exp(-x * tau) / (1.0 + np.exp(-BETA * x)) if x > 0
                         else -np.exp(x * (BETA - tau)) / (1.0 + np.exp(BETA * x)) for x in e], 1)

    other = BETA * (np.sin(0.5 * np.pi * (2.0 * grid.tau / BETA - 1.0) * 0.999) + 1.0) / 2.0
    dense = np.sort(np.concatenate([other, grid.tau * (1.0 - 1e-6)]))
    assert np.abs(grid.from_tau(dense, decay(dense)) - decay(grid.tau)).max() < 1e-6
    values = decay(grid.tau)
    assert grid.from_tau(grid.tau, values) is values


def test_dielectric_head_is_the_rpa_sum_over_states(si_hf, si_g0):
    mf, _ = si_hf
    grid, mu, G0 = si_g0
    scr = KPointDFScreening(mf, head=True)
    eps, C = np.asarray(mf.mo_energy), np.asarray(mf.mo_coeff)
    nk = len(eps)
    dfi = PBCDFIntegrals.from_scf(mf.cell, mf)
    G_minus = -np.stack([grid.reflect(g) for g in G0])
    nu = grid.iw['boson']
    for q in range(1, nk):
        Pi = np.stack([scr.polarizability(q, G0[:, t], G_minus[:, t], plane_wave=True)
                       for t in range(grid.ntau)])
        head = inverse_dielectric_head(grid.to_matsubara(Pi, 'boson'), scr, q)
        kc = dfi.kconserv_pair[q]
        off, n_ov = transition_layout(dfi, kc)[1:]
        nocc = dfi.nocc
        amp = np.zeros(n_ov, dtype=complex)
        for ki in range(nk):
            r = C[ki].conj().T @ scr.rho[q][ki] @ C[kc[ki]]
            amp[off[ki]:off[ki + 1]] = r[:nocc[ki], nocc[kc[ki]]:].ravel()
        omega, X, Y = CasidaSolver(*build_rpa_matrices(dfi, kc)).solve()
        p2 = np.abs(amp @ (X + Y)) ** 2
        v = 4.0 * np.pi / (mf.cell.vol * scr.qnorm[q] ** 2)
        ref = np.array([-(4.0 / nk) * v * np.sum(p2 * omega / (w ** 2 + omega ** 2))
                        for w in nu])
        assert np.abs(head - ref).max() < 1e-8


@pytest.fixture(scope='module')
def si_symmetric():
    cell = gto.M(a=SI_LATTICE, atom='Si 0 0 0; Si 1.3575 1.3575 1.3575',
                 basis='gth-szv', pseudo='gth-pade', verbose=0, precision=1e-12)
    mf = scf.KRHF(cell, cell.make_kpts([3, 3, 1]), exxdiv='ewald').density_fit()
    mf.conv_tol = 1e-12
    mf.kernel()
    symmetry = KMeshSymmetry(cell, mf.kpts)
    return mf, symmetry, KPointDFScreening(mf, head=True), \
        KPointDFScreening(mf, head=True, symmetry=symmetry)


def test_symmetric_fock_is_the_full_one(si_symmetric):
    mf, symmetry, full, sym = si_symmetric
    nk, nao = len(mf.kpts), mf.cell.nao_nr()
    X = np.random.default_rng(5).normal(size=(nk, nao, nao, 2)) @ [1.0, 1j]
    dm = symmetry.symmetrize(0.05 * (X + X.conj().transpose(0, 2, 1)))
    S, h = np.asarray(mf.get_ovlp()), np.asarray(mf.get_hcore())
    chi = exchange_madelung(mf)
    assert np.abs(fock_matrix_k(sym, h, S, dm, chi)
                  - fock_matrix_k(full, h, S, dm, chi)).max() < 1e-13


def test_symmetric_self_energy_is_the_full_one(si_symmetric):
    mf, symmetry, full, sym = si_symmetric
    assert symmetry.nop == 8 and len(sym.transfers) == 4
    assert [q for q in range(sym.nkpts) if sym.B[q] is not None] == list(sym.transfers)
    eps, C = np.asarray(mf.mo_energy), np.asarray(mf.mo_coeff)
    nocc = mf.cell.nelectron // 2
    mu = 0.5 * (eps[:, nocc - 1].max() + eps[:, nocc].min())
    grid = ir_pair(BETA, 3.0 * np.abs(eps - mu).max(), IR_EPS)
    G0 = reference_greens_function_k(grid, eps, C, mu)
    ref = gw_self_energy_k(grid, full, G0, head=True)
    assert np.abs(gw_self_energy_k(grid, sym, G0, head=True) - ref).max() < 1e-12

    def cycle(comm):
        own = KPointDFScreening(mf, head=True, symmetry=symmetry)
        return gw_self_energy_k(grid, own, G0, head=True)

    for sigma in run_simulated(cycle, 3):
        assert np.abs(sigma - ref).max() < 1e-12


@pytest.fixture(scope='module')
def tilted_hydrogen():
    """H2 along a diagonal of one face of an orthogonal cell: two mirrors of the lattice are none of the crystal, and on 3x2x2
    they join the two shortest images of some transfers."""
    x, y = 0.37 * np.cos(0.6), 0.37 * np.sin(0.6)
    cell = gto.M(a=np.diag([3.2, 3.6, 4.0]), atom=[('H', (-x, -y, 0.0)), ('H', (x, y, 0.0))], basis='gth-szv',
                 pseudo='gth-pade', verbose=0, precision=1e-12)
    mf = scf.KRHF(cell, cell.make_kpts([3, 2, 2])).density_fit()
    mf.conv_tol = 1e-12
    mf.kernel()
    return mf


def test_symmetric_cycle_with_the_head_is_the_full_one(tilted_hydrogen):
    mf = tilted_hydrogen
    runs = []
    for symmetry in (False, True):
        with pytest.warns(pbc_scgw.PeriodicScGWNotConverged, match='did not converge'):
            runs.append(scgw_k(mf, head=True, symmetry=symmetry, numerics=numerics(max_cycle=3, density_tol=1e-14)))
    full, folded = runs
    assert len(KMeshSymmetry(mf.cell, mf.kpts).irreducible) < 12
    for a, b in zip(full.history, folded.history):
        print(f"E {a['energy']:.10f} {b['energy'] - a['energy']:.1e}, eps^-1 {a['head_static']:.8f} "
              f"{b['head_static'] - a['head_static']:.1e}")
        assert abs(a['energy'] - b['energy']) < 1e-9 and abs(a['head_static'] - b['head_static']) < 1e-9
    assert np.abs(full.sigma_tau - folded.sigma_tau).max() < 1e-8


def test_symmetric_vertex_is_the_full_one(si_symmetric):
    mf, symmetry, _, _ = si_symmetric
    eps, C = np.asarray(mf.mo_energy), np.asarray(mf.mo_coeff)
    nocc = mf.cell.nelectron // 2
    mu = 0.5 * (eps[:, nocc - 1].max() + eps[:, nocc].min())
    grid = ir_pair(BETA, 3.0 * np.abs(eps - mu).max(), IR_EPS)
    G0 = reference_greens_function_k(grid, eps, C, mu)
    S = np.asarray(mf.get_ovlp())
    full = KPointDFScreening(mf, all_transfers=True)
    ref = gw_gamma_inf_self_energy_k(grid, full, G0, S)
    sym = KPointDFScreening(mf, all_transfers=True, symmetry=symmetry)
    assert np.abs(gw_gamma_inf_self_energy_k(grid, sym, G0, S) - ref).max() < 1e-12

    def build(comm):
        own = KPointDFScreening(mf, all_transfers=True, symmetry=symmetry)
        return gw_gamma_inf_self_energy_k(grid, own, G0, S)

    for sigma in run_simulated(build, 3):
        assert np.abs(sigma - ref).max() < 1e-12


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-s']))
