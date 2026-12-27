"""The q -> 0 head of W in the spectral k-point routes: against the imaginary-axis head of scGW, against the RPA sum over
states, and against the uniform shift it must give the BSE."""
import functools
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf.pbc import gto, scf

from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import IR_EPS
from src.SingleReference.Periodic.pbc_amplitudes import get_chi_b_vertex
from src.SingleReference.Periodic.pbc_bse_operator import zero_transfer
from src.SingleReference.Periodic.pbc_dlin import KPointDlinGWGammaInf
from src.SingleReference.Periodic.pbc_head import DielectricHead
from src.SingleReference.Periodic.pbc_head_limit import PeriodicHeadMissing
from src.SingleReference.Periodic.pbc_integrals import PBCDFIntegrals
from src.SingleReference.Periodic.pbc_scgw import ir_pair
from src.SingleReference.Periodic.pbc_scgw_sigma import (KPointDFScreening, head_correction_k,
                                                         inverse_dielectric_head,
                                                         reference_greens_function_k)
from src.SingleReference.Periodic.pbc_self_energy import solve_bse_all_q, solve_rpa_all_q
from src.SingleReference.Periodic.pbc_symmetry import KMeshSymmetry

BETA = 300.0


@functools.lru_cache(maxsize=None)
def silicon_on(mesh):
    """(mean field, one-shot run with head, without head) of Si, both runs on the same orbitals: the tests join the plane-wave
    amplitudes of one run to the RPA vectors of the other, and two diagonalizations need not turn a degenerate pair alike."""
    cell = gto.M(a=2.715 * (np.ones((3, 3)) - np.eye(3)), atom='Si 0 0 0; Si 1.3575 1.3575 1.3575',
                 basis='gth-szv', pseudo='gth-pade', verbose=0)
    mf = scf.KRHF(cell, cell.make_kpts(mesh)).density_fit()
    mf.conv_tol = 1e-11
    mf.kernel()
    calc = KPointDlinGWGammaInf(mf, head=True)
    bare = KPointDlinGWGammaInf(mf, start=calc.start)
    for S, one, other in zip(np.asarray(mf.get_ovlp()), calc.start.mo_coeff, bare.start.mo_coeff):
        assert np.abs(one.conj().T @ S @ other - np.eye(one.shape[1])).max() < 1e-10
    return mf, calc, bare


@functools.lru_cache(maxsize=None)
def chain_of_lithium_hydride():
    """A tetragonal crystal, one tensor in the fit, on the smallest mesh that determines it."""
    cell = gto.M(a=np.diag([3.5, 3.5, 3.2]), atom='H 0 0 0; Li 0 0 1.6', basis='gth-szv', pseudo='gth-pade', verbose=0)
    mf = scf.KRHF(cell, cell.make_kpts([2, 1, 2])).density_fit()
    mf.conv_tol = 1e-11
    mf.kernel()
    calc = KPointDlinGWGammaInf(mf, head=True)
    return mf, calc, KPointDlinGWGammaInf(mf, start=calc.start)


@pytest.fixture(scope='module')
def silicon():
    """Two shells of transfers, both in the fit."""
    return silicon_on((2, 2, 1))


def test_static_head_is_the_rpa_sum_over_states(silicon):
    _, _, bare = silicon
    calc = silicon[1]
    Omega, a = calc.head.poles(solve_rpa_all_q(bare.dfints))
    print(f'eps^-1 {calc.eps_inverse:.6f}, transfers in the fit {len(calc.head.used)}, weights {calc.head.weight}')
    assert len(np.unique(np.round(calc.head.qnorm[calc.head.used], 8))) == 2
    assert abs(calc.eps_inverse - (1.0 - 2.0 * np.sum(a / Omega) / calc.head.madelung)) < 1e-9


@pytest.mark.parametrize('mesh', [(2, 2, 1), (3, 1, 1), None])       # on 3x1x1 q and -q differ; None: not cubic
def test_self_energy_head_is_that_of_the_imaginary_axis(mesh):
    mf, calc, bare = chain_of_lithium_hydride() if mesh is None else silicon_on(mesh)
    eps, C = calc.start.mo_energy, calc.start.mo_coeff
    nocc = calc.dfints.nocc[0]
    mu = 0.5 * (eps[:, nocc - 1].max() + eps[:, nocc].min())
    grid = ir_pair(BETA, 3.0 * np.abs(eps - mu).max(), IR_EPS)
    G = reference_greens_function_k(grid, eps, C, mu)
    G_minus = -np.stack([grid.reflect(g) for g in G])
    scr = KPointDFScreening(mf, head=True, all_transfers=True)
    eps_head = np.zeros((len(eps), grid.nw('boson')), dtype=complex)
    for q in range(1, len(eps)):
        Pi = np.stack([scr.polarizability(q, G[:, t], G_minus[:, t], plane_wave=True) for t in range(grid.ntau)])
        eps_head[q] = inverse_dielectric_head(grid.to_matsubara(Pi, 'boson'), scr, q)
    sigma = head_correction_k(grid, scr, G, eps_head)
    rpa = solve_rpa_all_q(bare.dfints)
    z = 1j * grid.iw['fermion'] + mu
    for k in range(len(eps)):
        want = np.einsum('mp,wmn,nq->wpq', C[k].conj(), grid.to_matsubara(sigma[k], 'fermion'), C[k], optimize=True)
        w, ca, al = calc.head.self_energy_poles(rpa, k, np.eye(calc.dfints.nmo))
        got = np.stack([(al / (x - w[:, None])).T @ ca.conj() + (ca / (x - w[:, None])).T @ al.conj() for x in z])
        print(f'k {k}: largest {np.abs(want).max():.3e}, difference {np.abs(got - want).max():.2e}')
        assert np.abs(got - want).max() < 1e-7


def test_static_head_shifts_every_pair_of_the_bse(silicon):
    """The head adds -chi eps^-1 to the diagonal of A alone, the shift of a rigid lowering of the virtual levels."""
    _, calc, bare = silicon
    d = bare.dfints
    lowered = d.mo_energy.copy()
    for k in range(d.nkpts):
        lowered[k, d.nocc[k]:] -= calc.head.madelung * calc.eps_inverse
    want = solve_bse_all_q(d, bare.W_all, mo_energy=lowered)
    assert max(np.abs(a[0] - b[0]).max() for a, b in zip(calc.excitons, want)) < 1e-10


def test_without_the_head_every_excitation_is_too_high(silicon):
    """By chi eps^-1 at least: the change of an excitation energy with a constant on the diagonal of A is
    |X|^2 + |Y|^2, which is 1 + 2 |Y|^2."""
    _, calc, bare = silicon
    constant = calc.head.madelung * calc.eps_inverse
    for (with_head, *_), (without, *_) in zip(calc.excitons, bare.excitons):
        change = np.sort(without) - np.sort(with_head)
        print(f'chi eps^-1 {constant:.6f} Ha, change of the energies {change.min():.6f} to {change.max():.6f}')
        assert change.min() > constant - 1e-9
        assert change[0] < 1.05 * constant


def test_a_run_without_the_head_warns(silicon):
    mf = silicon[0]
    flags = []
    with collecting(flags), pytest.warns(PeriodicHeadMissing):
        KPointDlinGWGammaInf(mf)
    assert [f['flag'] for f in flags] == ['pbc_dlin_no_head']
    with warnings.catch_warnings():
        warnings.simplefilter('error', PeriodicHeadMissing)
        KPointDlinGWGammaInf(mf, head=True)


def test_static_head_of_the_vertex_is_the_exciton_vector(silicon):
    """W between equal orbitals at zero transfer: chi_b[i, a] gains nk chi eps^-1 Y_ia and nothing else."""
    _, calc, bare = silicon
    d, q, kp = bare.dfints, 1, 2
    _, X, Y = calc.excitons[q]
    X, Y = X[:, :3], Y[:, :3]
    diff = sum(get_chi_b_vertex(calc.dfints, q, calc.W_all, X, Y, kp)) - sum(get_chi_b_vertex(d, q, bare.W_all, X, Y, kp))
    n = d.nocc[0]
    assert np.abs(diff[:, :n, :n]).max() < 1e-12 and np.abs(diff[:, n:, n:]).max() < 1e-12
    km = int(np.flatnonzero(d.kconserv_pair[q] == kp)[0])
    start = sum(d.nocc[k] * (d.nmo - d.nocc[d.kconserv_pair[q, k]]) for k in range(km))
    block = Y[start:start + n * (d.nmo - n)].reshape(n, d.nmo - n, -1).transpose(2, 0, 1)
    assert np.abs(diff[:, :n, n:] - d.nkpts * calc.head.madelung * calc.eps_inverse * block).max() < 1e-10


def test_head_leaves_the_occupied_virtual_self_energy_alone(silicon):
    _, calc, _ = silicon
    n = calc.dfints.nocc[1]
    w, ca, al = calc.head.self_energy_poles(calc.excitons, 1, np.eye(calc.dfints.nmo))
    assert np.abs(np.einsum('Kp,Kq->pq', al[:, :n], ca[:, n:])).max() == 0.0


def test_partly_filled_levels_have_no_head(silicon):
    """The pair layout counts every orbital above 1e-8 as full."""
    _, calc, bare = silicon
    d = bare.dfints
    occ = d.mo_occ.copy()
    occ[0, d.nocc[0] - 1:d.nocc[0] + 1] = 1.9, 0.1
    smeared = PBCDFIntegrals(d.L, d.kconserv_pair, d.mo_energy, occ, d.kpts, cell=d.cell)
    with pytest.raises(ValueError, match='closed-shell insulator'):
        DielectricHead(smeared, calc.start.mo_coeff, 2)


def test_a_metal_without_smearing_has_no_head(silicon):
    """Occupations of 2 and 0 alone, one level more filled at one k-point than at the others."""
    _, calc, bare = silicon
    d = bare.dfints
    occ = d.mo_occ.copy()
    occ[0, d.nocc[0]] = 2.0
    metal = PBCDFIntegrals(d.L, d.kconserv_pair, d.mo_energy, occ, d.kpts, cell=d.cell)
    with pytest.raises(ValueError, match='depending on the k-point'):
        DielectricHead(metal, calc.start.mo_coeff, 2)


def test_the_head_of_a_long_supercell_is_negative():
    """The Madelung constant of a 4x1x1 mesh of cubes is negative, and with it the head: the pole weights and the auxiliary
    function of the static W carry the sign, and the levels are finite."""
    cell = gto.M(a=np.eye(3) * 4.0, atom='He 0 0 0', basis='gth-dzvp', pseudo='gth-pade', verbose=0)
    mf = scf.KRHF(cell, cell.make_kpts([4, 1, 1])).density_fit()
    mf.conv_tol = 1e-11
    mf.kernel()
    calc = KPointDlinGWGammaInf(mf, head=True)
    d, bare = calc.dfints, KPointDlinGWGammaInf(mf, start=calc.start)
    assert calc.head.madelung < 0.0 < calc.eps_inverse < 1.0
    zero, m = zero_transfer(d), 2
    static = (d.L[zero][:, -1, m, m] ** 2 * calc.W_all[zero][-1, -1] / d.nkpts).real
    assert np.abs(static - calc.head.madelung * calc.eps_inverse).max() < 1e-12
    grid = 0.7j + np.arange(3)
    w, ca, al = calc.head.self_energy_poles(solve_rpa_all_q(bare.dfints), 0, np.eye(d.nmo))
    Omega, a = calc.head.poles(solve_rpa_all_q(bare.dfints))
    sign = np.where(np.arange(d.nmo) < d.nocc[0], 1.0, -1.0)
    want = np.array([[np.sum(a / (z - (e - s * Omega))) for e, s in zip(d.mo_energy[0], sign)] for z in grid])
    got = np.array([2.0 * np.sum((al * ca.conj()).real / (z - w[:, None]), axis=0) for z in grid])
    assert np.abs(got - want).max() < 1e-12
    assert np.isfinite(calc.qp_energies(0, calc.static_fock()[0], 1, 1)[1]).all()


def test_the_head_is_the_same_from_one_transfer_of_each_star():
    """H2 along a diagonal of one face of an orthogonal cell, on a mesh with several shortest images of some transfers."""
    x, y = 0.37 * np.cos(0.6), 0.37 * np.sin(0.6)
    cell = gto.M(a=np.diag([3.2, 3.6, 4.0]), atom=[('H', (-x, -y, 0.0)), ('H', (x, y, 0.0))], basis='gth-szv',
                 pseudo='gth-pade', verbose=0, precision=1e-12)
    mf = scf.KRHF(cell, cell.make_kpts([3, 2, 2])).density_fit()
    mf.conv_tol = 1e-12
    mf.kernel()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', PeriodicHeadMissing)
        bare = KPointDlinGWGammaInf(mf)
    groups = [KMeshSymmetry(cell, mf.kpts), KMeshSymmetry.time_reversal_only(cell, mf.kpts)]
    full, *folded = (DielectricHead(bare.dfints, bare.start.mo_coeff, 2, rep).static_limit()
                     for rep in [None] + [group.transfer_rep for group in groups])
    for one in folded:
        print(f'eps^-1 {full[0]:.8f} {one[0] - full[0]:.1e}, head {full[1]:.8f} Ha {one[1] - full[1]:.1e}')
        assert np.abs(np.subtract(one, full)).max() < 1e-9


def test_one_k_point_has_no_head():
    cell = gto.M(a=np.eye(3) * 4.0, atom='He 0 0 0', basis='gth-dzvp', pseudo='gth-pade', verbose=0)
    mf = scf.KRHF(cell, cell.make_kpts([1, 1, 1])).density_fit()
    mf.kernel()
    with pytest.raises(ValueError):
        KPointDlinGWGammaInf(mf, head=True)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-s']))
