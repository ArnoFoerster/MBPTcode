"""One-shot GWGammaInf on F[D0 + dD] at k-points: against the molecular scheme at one k-point, under a change of the
orbital gauge, and against the folded supercell."""
import copy
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import lib
from pyscf.pbc import dft, gto, scf
from pyscf.pbc.dft.gen_grid import UniformGrids

from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import HARTREE_TO_EV
from src.Base.numerics.numerics import Numerics
from src.Base.utils.linear_algebra.orthogonalization import real_span
from src.SingleReference.GW.self_energy import SelfEnergySolver
from src.SingleReference.LinearResponse.casida import CasidaSolver
from src.SingleReference.LinearResponse.linear_response import LinearResponseSolver
from src.SingleReference.Periodic import pbc_dlin, pbc_riccati
from src.SingleReference.Periodic.pbc_dlin import (FockBuilder, KPointDlinGWGammaInf, qp_root, semicanonical_kpts,
                                                      transfer_poles)
from src.SingleReference.Periodic.pbc_self_energy import sigma_vertex_diag, solve_bse_all_q
from src.Solvers.qp_equation import PoleSum, find_qp_root

LENGTH = 3.2                  # chain period of the LiH cell (Angstrom)
MESH = (30, 30, 27)           # FFT mesh of one cell; a supercell of n cells takes n times the last entry
QP_BAR_EV = 1e-3              # agreement of quasiparticle energies between two routes
FOLD_BAR = 1e-7               # Ha, primitive mesh against folded supercell


def lih_chain(ncell=1):
    """LiH cells stacked along z, polar along the chain so that f_ov of a PBE start is not zero."""
    cell = gto.Cell()
    cell.atom = [[s, (0.0, 0.0, z + i * LENGTH)] for i in range(ncell) for s, z in (('H', 0.0), ('Li', 1.6))]
    cell.a = np.diag([3.5, 3.5, LENGTH * ncell])
    cell.basis, cell.pseudo = {'H': 'gth-dzvp', 'Li': 'gth-szv'}, 'gth-pade'
    cell.mesh = [MESH[0], MESH[1], MESH[2] * ncell]
    cell.verbose = 0
    return cell.build()


def mean_field(cell, kmesh, xc):
    """Converged KRKS (or KRHF for xc None) with GDF."""
    kpts = cell.make_kpts(kmesh)
    mf = scf.KRHF(cell, kpts) if xc is None else dft.KRKS(cell, kpts, xc=xc)
    mf = mf.density_fit()
    if xc is not None:
        # density_fit() switches to atom-centred grids, which differ between a cell and its supercell
        mf.grids = UniformGrids(cell)
    mf.conv_tol, mf.conv_tol_grad = 1e-11, 1e-7
    mf.kernel()
    assert mf.converged
    return mf


def molecular_reference(cell, xc, nshow):
    """The molecular one-shot scheme in real algebra on a Gamma-point mean field: frontier diagonal quasiparticle
    energies and dD in the AO basis."""
    mf = (scf.RHF(cell) if xc is None else dft.RKS(cell, xc=xc)).density_fit()
    if xc is not None:
        mf.grids = UniformGrids(cell)
    mf.conv_tol, mf.conv_tol_grad = 1e-11, 1e-7
    mf.kernel()
    hf = scf.RHF(cell, exxdiv='ewald')
    hf.with_df = mf.with_df
    hcore = hf.get_hcore()

    def fock(C, D):
        vj, vk = hf.get_jk(cell, 2.0 * C @ D @ C.T, hermi=1)
        return hcore + vj - 0.5 * vk

    C0 = mf.mo_coeff.real
    n, no = C0.shape[1], int((mf.mo_occ > 1).sum())
    D0 = np.diag((np.arange(n) < no).astype(float))
    F = C0.T @ fock(C0, D0) @ C0
    eo, Uo = np.linalg.eigh(F[:no, :no])
    ev, Uv = np.linalg.eigh(F[no:, no:])
    e, C = np.concatenate([eo, ev]), np.hstack([C0[:, :no] @ Uo, C0[:, no:] @ Uv])
    f_ov = Uo.T @ F[:no, no:] @ Uv
    B = np.concatenate([np.einsum('mp,kmn,nq->kpq', C, lib.unpack_tril(np.asarray(L)), C, optimize=True)
                        for L in mf.with_df.loop()])
    lr = LinearResponseSolver(e, coeff_df=B, spin_mode='restricted')
    W0 = lr.static_screening_aux(no)
    om, X, Y = CasidaSolver(*lr.build_casida_matrices(no, lBSE=True, W_aux=W0)).solve(tda=False)
    se = SelfEnergySolver(e, df_coeff=B, spin_mode='restricted')
    ca = se.get_chi_a(no, X, Y)
    al = ca - 0.5 * se.get_chi_b_vertex(no, X, Y, eri_w=W0)
    s = np.where(np.arange(n) < no, 1.0, -1.0)
    w = (e[None, :] - s[None, :] * om[:, None]).ravel()
    ca, al, occupied = ca.reshape(-1, n), al.reshape(-1, n), np.tile(s, len(om)) > 0
    R = np.einsum('kp,kq->kpq', al, ca) + np.einsum('kp,kq->kpq', ca, al)

    dD = np.zeros((n, n))
    for p in range(n):
        for q in range(n):
            # residues below mu of R / ((z - e_p)(z - e_q)(z - w)), closed on the side without the double pole
            if p < no and q < no:
                r = ~occupied
                dD[p, q] = -np.sum(R[r, p, q] / ((w[r] - e[p]) * (w[r] - e[q])))
            elif p >= no and q >= no:
                r = occupied
                dD[p, q] = np.sum(R[r, p, q] / ((w[r] - e[p]) * (w[r] - e[q])))
            else:
                i, a = min(p, q), max(p, q)
                at = np.where(occupied, e[a], e[i])
                dD[p, q] = (np.sum(R[:, i, a] / (at - w)) + f_ov[i, a - no]) / (e[i] - e[a])
    level, U = np.linalg.eigh(C.T @ fock(C, D0 + dD) @ C)
    qp = []
    for j in range(no - nshow, no + nshow):
        res = 2.0 * (ca @ U[:, j]) * (al @ U[:, j])
        x = level[j]
        for _ in range(100):
            step = (level[j] + np.sum(res / (x - w)) - x) / (1.0 + np.sum(res / (x - w) ** 2))
            x += step
        qp.append(x)
    return np.array(qp), C @ dD @ C.T, np.abs(f_ov).max()


def test_a_span_closed_under_conjugation_has_real_orbitals():
    rng = np.random.default_rng(11)
    M = rng.standard_normal((7, 7))
    S = M @ M.T + 7.0 * np.eye(7)
    level, V = np.linalg.eigh(S)
    R = (V / np.sqrt(level))[:, :3]                                       # real, R^T S R = 1
    G = np.linalg.qr(rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3)))[0]
    got = real_span(R @ G, S)
    assert np.isrealobj(got)
    assert np.abs(got.T @ S @ got - np.eye(3)).max() < 1e-12
    assert np.abs(got @ got.T - R @ R.T).max() < 1e-12                    # the same span
    with pytest.raises(ValueError, match='closed under complex'):
        real_span(((V[:, :3] + 1j * V[:, 3:6]) / np.sqrt(level[:3] + level[3:6])), S)


def all_levels(calc, n_virt):
    """Sorted quasiparticle energies of every occupied and the n_virt lowest virtual levels of each k-point."""
    F = calc.static_fock()
    occ, vir = [], []
    for k in range(calc.dfints.nkpts):
        n = calc.dfints.nocc[k]
        _, x, _, ok = calc.qp_energies(k, F[k], n, n_virt, coupled=False)
        assert ok.all()
        occ.extend(x[:n])
        vir.extend(x[n:])
    return np.sort(occ), np.sort(vir)


@pytest.mark.parametrize('xc', [None, 'pbe'])
def test_one_k_point_is_the_molecular_scheme(xc):
    cell = lih_chain()
    calc = KPointDlinGWGammaInf(mean_field(cell, [1, 1, 1], xc))
    qp, dm, f_max = molecular_reference(cell, xc, nshow=2)
    C = calc.start.mo_coeff[0]
    _, x, _, _ = calc.qp_energies(0, calc.static_fock()[0], 2, 2, coupled=False)
    print(f'xc {xc}: f_ov {f_max:.2e}, density {np.abs(C @ calc.dD[0] @ C.conj().T - dm).max():.2e}, '
          f'QP {np.abs(x - qp).max() * HARTREE_TO_EV:.2e} eV')
    assert np.abs(C @ calc.dD[0] @ C.conj().T - dm).max() < 1e-5
    assert np.abs(x - qp).max() * HARTREE_TO_EV < QP_BAR_EV


def test_a_hartree_fock_start_is_its_own_semicanonical_start():
    mf = mean_field(lih_chain(), [1, 1, 3], None)
    start = KPointDlinGWGammaInf(mf).start
    assert max(np.abs(f).max() for f in start.f_ov) < 1e-6
    assert np.abs(start.mo_energy - np.asarray(mf.mo_energy)).max() < 1e-6


@pytest.mark.parametrize('head, mesh', [(False, [1, 1, 3]), (True, [2, 1, 3])])
def test_the_orbital_gauge_of_the_start_does_not_matter(head, mesh):
    """Independent random unitaries of the occupied and of the virtual orbitals at every k-point, k and -k apart. The crystal is
    tetragonal: the q -> 0 head needs transfers across the chain too, and is refused on a mesh along it."""
    mf = mean_field(lih_chain(), mesh, 'pbe')
    rng = np.random.default_rng(7)
    turned = copy.copy(mf)
    C = np.array(mf.mo_coeff, dtype=np.complex128)
    for k in range(len(C)):
        n = int((np.asarray(mf.mo_occ[k]) > 1).sum())
        for block in (slice(0, n), slice(n, C.shape[2])):
            m = C[k][:, block].shape[1]
            Q = np.linalg.qr(rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m)))[0]
            C[k][:, block] = C[k][:, block] @ Q
    turned.mo_coeff = C
    a, b = KPointDlinGWGammaInf(mf, head=head), KPointDlinGWGammaInf(turned, head=head)
    assert max(np.abs(f).max() for f in a.start.f_ov) > 1e-3
    for one, other in zip(all_levels(a, 2), all_levels(b, 2)):
        print(f'gauge {np.abs(one - other).max():.2e} Ha')
        assert np.abs(one - other).max() < 1e-7


def test_a_k_mesh_is_its_folded_supercell():
    """Three k-points, where q and -q differ, against the threefold supercell at one k-point."""
    prim = KPointDlinGWGammaInf(mean_field(lih_chain(), [1, 1, 3], 'pbe'))
    sup = KPointDlinGWGammaInf(mean_field(lih_chain(3), [1, 1, 1], 'pbe'))
    trace = sum(np.trace(d).real for d in prim.dD)
    size = np.linalg.norm(np.concatenate([np.ravel(d) for d in prim.dD])), np.linalg.norm(sup.dD[0])
    print(f'trace {trace:.2e} (supercell {np.trace(sup.dD[0]).real:.2e}), |dD| {size[0]:.8f} against {size[1]:.8f}')
    assert abs(trace) < 1e-8
    assert abs(size[0] - size[1]) < FOLD_BAR
    occ, vir = all_levels(prim, 2)
    occ_s, vir_s = all_levels(sup, 6)
    print(f'folding: occupied {np.abs(occ - occ_s).max():.2e}, virtual {np.abs(vir[:3] - vir_s[:3]).max():.2e} Ha')
    assert np.abs(occ - occ_s).max() < FOLD_BAR
    assert np.abs(vir[:3] - vir_s[:3]).max() < FOLD_BAR


def test_the_poles_give_the_diagonal_vertex_self_energy():
    calc = KPointDlinGWGammaInf(mean_field(lih_chain(), [1, 1, 3], 'pbe'))
    d = calc.dfints
    excitons = solve_bse_all_q(d, calc.W_all, mo_energy=d.mo_energy)
    for k, n in ((1, d.nocc[1] - 1), (2, d.nocc[2])):
        x = d.mo_energy[k][n]
        want = sigma_vertex_diag(d, excitons, calc.W_all, k, n, x, eta=1e-9)
        parts = [transfer_poles(d, excitons[q], calc.W_all, k, q) for q in range(d.nkpts)]
        got = sum(np.sum(2.0 * (al[:, n] * ca[:, n].conj()).real / (x - w)) for w, _, ca, al in parts)
        assert abs(got - want) < 1e-9
        # the same from the irreducible transfers and the pairs (k, q) of the orbits
        w, ca, al = calc.poles(k, np.eye(d.nmo))
        assert abs(np.sum(2.0 * (al[:, n] * ca[:, n].conj()).real / (x - w)) - want) < 1e-9


def test_a_mesh_without_gamma_sums_its_own_transfers():
    """k = -3/8, -1/8, 1/8, 3/8: the transfers are 0, 1/4, 1/2 and 3/4, and the index of -q is not that of -k."""
    cell = lih_chain()
    kpts = cell.make_kpts([1, 1, 4], with_gamma_point=False)
    assert np.abs(cell.get_scaled_kpts(kpts)[:, 2]).min() > 0.1
    mf = scf.KRHF(cell, kpts).density_fit()
    mf.conv_tol, mf.conv_tol_grad = 1e-11, 1e-7
    mf.kernel()
    calc = KPointDlinGWGammaInf(mf)
    d = calc.dfints
    excitons = solve_bse_all_q(d, calc.W_all, mo_energy=d.mo_energy)
    for k in range(d.nkpts):
        w, ca, al = calc.poles(k, np.eye(d.nmo))
        for n in (d.nocc[k] - 1, d.nocc[k]):
            x = d.mo_energy[k][n]
            want = sigma_vertex_diag(d, excitons, calc.W_all, k, n, x, eta=1e-9)
            assert abs(np.sum(2.0 * (al[:, n] * ca[:, n].conj()).real / (x - w)) - want) < 1e-7


def test_the_core_hamiltonian_is_that_of_the_mean_field():
    """Scalar-relativistic X2C: a Hartree-Fock determinant is its own semicanonical start."""
    cell = gto.M(a=np.eye(3) * 4.0, atom='Ne 0 0 0', basis='6-31g', verbose=0)
    mf = scf.KRHF(cell, cell.make_kpts([1, 1, 1])).density_fit().sfx2c1e()
    mf.conv_tol, mf.conv_tol_grad = 1e-11, 1e-7
    mf.kernel()
    start = semicanonical_kpts(mf, FockBuilder(mf))
    assert np.abs(start.mo_energy - np.asarray(mf.mo_energy)).max() < 1e-5


@pytest.mark.parametrize('first, second', [(None, 'ewald'), ('ewald', None)])
def test_a_start_of_another_exxdiv_is_refused(first, second):
    cell = gto.M(a=np.eye(3) * 4.0, atom='He 0 0 0', basis='gth-dzvp', pseudo='gth-pade', verbose=0)
    mf = scf.KRHF(cell, cell.make_kpts([1, 1, 1])).density_fit()
    mf.conv_tol = 1e-11
    mf.kernel()
    calc = KPointDlinGWGammaInf(mf, exxdiv=first)
    for start in (calc.start, calc.updated_start()):
        assert start.exxdiv == first
        KPointDlinGWGammaInf(mf, exxdiv=first, start=start)
        with pytest.raises(ValueError, match='exxdiv'):
            KPointDlinGWGammaInf(mf, exxdiv=second, start=start)


# (residue, position) of the poles of Sigma for a level at 0 Ha (Ha^2, Ha), and the energy and the weight of its quasiparticle
POLES = {
    # Sigma(0) = 0: the level solves its own equation, with Z = 1 / 17.04
    'satellite at the level': ([(0.04, 1.0), (1e-4, -0.0025)], -0.041, 0.91),
    # ... and a weak pole 0.8 mHa above the quasiparticle
    'pole beside the quasiparticle': ([(0.04, 1.0), (1e-4, -0.0025), (2e-7, -0.04042)], -0.0412, 0.71),
    # roots at -0.28 and 1.78 mHa with the pole between them
    'two roots around a pole': ([(1e-3, -1.0), (1e-6, 5e-4)], 0.00178, 0.62),
    'negative residue': ([(0.04, 1.0), (1e-4, -0.0025), (2e-7, -0.04042), (-1e-4, 2.0)], -0.0412, 0.70),
}


def amplitudes(poles, a=(1.0,), b=(1.0,)):
    """w, ca and al of poles with residue R on level 0; ca_p and al_p of the other levels are a_p and b_p times those of
    level 0."""
    R, w = np.array(poles).T
    ca = np.sqrt(0.5 * np.abs(R))[:, None] * np.array(a, dtype=complex)
    return w, ca, (np.sign(R) * np.sqrt(0.5 * np.abs(R)))[:, None] * np.array(b, dtype=complex)


def every_root(e, w, ca, al):
    """[(x, Z, weight on level 0)] of e + sum_i (al_i ca_i^T + ca_i al_i^T) / (x - w_i), from the eigenvalues of one matrix
    over the levels and two states per pole: the residue is (p p^T - m m^T) with p, m = (al +- ca) / sqrt(2)."""
    ca, al = ca.real, al.real
    g = np.concatenate([al + ca, al - ca]) / np.sqrt(2.0)
    sign, at = np.repeat([1.0, -1.0], len(w)), np.concatenate([w, w])
    there = np.linalg.norm(g, axis=1) > 0
    g, sign, at = g[there], sign[there], at[there]
    x = np.linalg.eigvals(np.block([[np.diag(e), g.T], [sign[:, None] * g, np.diag(at)]]))
    out = []
    for y in x[np.abs(x.imag) < 1e-12].real:
        val, vec = np.linalg.eigh(np.diag(e) + (g.T * (sign / (y - at))) @ g)
        v = vec[:, np.argmin(np.abs(val - y))]
        z = 1.0 / (1.0 + np.sum(sign * (g @ v) ** 2 / (y - at) ** 2))
        out.append((y, z, v[0] ** 2 * z))
    return out


@pytest.mark.parametrize('nlevel', [1, 2])
@pytest.mark.parametrize('case', POLES)
def test_the_quasiparticle_is_the_root_of_largest_weight(case, nlevel):
    """Newton from the level ends on a satellite in every case. On the second level al is not parallel to ca, so that every
    residue matrix has a negative eigenvalue."""
    poles, energy, weight = POLES[case]
    e = np.array([0.0, 0.3])[:nlevel]
    w, ca, al = amplitudes(poles, [1.0, 0.3][:nlevel], [1.0, -0.15][:nlevel])
    want = max((r for r in every_root(e, w, ca, al) if 0 < r[1] <= 1), key=lambda r: r[2])
    assert abs(want[0] - energy) < 1e-3 and abs(want[1] - weight) < 0.05
    x, z, ok = qp_root(e, w, ca, al, 0, Numerics().pbc_dlin)
    assert ok and abs(x - want[0]) < 1e-9 and abs(z - want[1]) < 1e-5


def test_a_first_root_of_weight_above_one_is_no_quasiparticle():
    """Poles of negative residue can give a root more than the whole weight. Newton ends on one with Z = 1.31, the quasiparticle
    has 0.74."""
    e, (w, ca, al) = np.zeros(1), amplitudes([(1e-4, 0.015), (-1.1e-4, -0.019), (-6.1e-4, 0.059)])
    settings = Numerics().pbc_dlin
    first = pbc_dlin._newton_root(e, w, ca, al, 0.0, np.ones(1, dtype=complex), settings)
    assert first[2] and abs(first[0] + 0.00245) < 1e-4 and abs(first[1] - 1.307) < 1e-2
    want = max((r for r in every_root(e, w, ca, al) if 0 < r[1] <= 1), key=lambda r: r[1])
    assert abs(want[0] - 0.0253) < 1e-3 and abs(want[1] - 0.743) < 1e-2
    x, z, ok = qp_root(e, w, ca, al, 0, settings)
    assert ok and abs(x - want[0]) < 1e-9 and abs(z - want[1]) < 1e-5


def test_a_first_root_just_above_one_is_not_given_up_for_a_satellite():
    """A pole of negative residue 1 Ha away makes Z = 1.001. The second start ends on the satellite at the other pole, with
    Z = 1e-5: the first root stays."""
    e, (w, ca, al) = np.zeros(1), amplitudes([(-1e-3, 1.0), (1e-5, -1.0)])
    settings = Numerics().pbc_dlin
    first = pbc_dlin._newton_root(e, w, ca, al, 0.0, np.ones(1, dtype=complex), settings)
    assert first[2] and abs(first[0] - 0.001011) < 1e-6 and abs(first[1] - 1.000993) < 1e-6
    satellite = root_from_every_pole(e, w, ca, al, settings)
    assert satellite[2] and abs(satellite[0] + 1.0) < 1e-4 and 0.0 < satellite[1] < 1e-4
    assert qp_root(e, w, ca, al, 0, settings) == first[:3]


def with_weak_poles(case, nlevel):
    """(e, w, ca, al) of a case of `POLES` with 6000 poles of 1e-7 Ha^2 more: 3000 of positive residue 0.3 to 0.6 Ha below the
    level and 3000 of negative residue as far above. Together they push the level up by 1.4 mHa, which e_0 takes back."""
    d = np.linspace(0.6, 0.3, 3000)
    weak = [(1e-7, -x) for x in d] + [(-1e-7, x) for x in d]
    e = np.array([-2e-7 * np.sum(1.0 / d), 0.3])[:nlevel]
    return (e, *amplitudes(POLES[case][0] + weak, [1.0, 0.3][:nlevel], [1.0, -0.15][:nlevel]))


def root_from_every_pole(e, w, ca, al, settings):
    """The root Newton reaches from the root of largest weight of level 0's diagonal equation on all its poles."""
    residue = 2.0 * (al[:, 0] * ca[:, 0].conj()).real
    start = find_qp_root(PoleSum(residue, w, e[0], tol=settings.root_tol), e[0]).w
    return pbc_dlin._newton_root(e, w, ca, al, start, np.eye(len(e), dtype=complex)[0], settings)[:3]


@pytest.mark.parametrize('nlevel', [1, 2])
@pytest.mark.parametrize('case', POLES)
def test_weak_poles_left_out_of_the_start(case, nlevel):
    """Only the start leaves poles out: the root is that of the full equation."""
    settings, equation = Numerics().pbc_dlin, with_weak_poles(case, nlevel)
    assert len(equation[1]) > 2 * pbc_dlin.PBC_DLIN_START_POLES
    want = root_from_every_pole(*equation, settings)
    assert want[2] and abs(want[0] - POLES[case][1]) < 1e-3 and abs(want[1] - POLES[case][2]) < 0.05
    x, z, ok = qp_root(*equation, 0, settings)
    assert ok and abs(x - want[0]) < 1e-9 and abs(z - want[1]) < 1e-5


def test_left_out_poles_on_one_side_of_the_level():
    """4000 weak poles of positive residue below the level: their sum still changes between the level and the root. It is
    taken at the level, which puts the start less than 0.1 mHa off, on the side away from the pole 0.8 mHa above the root, so Newton
    ends on the root of the full equation."""
    settings, d = Numerics().pbc_dlin, np.linspace(0.6, 0.3, 4000)
    _, energy, weight = POLES['pole beside the quasiparticle']
    equation = (np.array([-1e-7 * np.sum(1.0 / d)]),
                *amplitudes(POLES['pole beside the quasiparticle'][0] + [(1e-7, -x) for x in d]))
    want = root_from_every_pole(*equation, settings)
    assert want[2] and abs(want[0] - energy) < 1e-3 and abs(want[1] - weight) < 0.05
    x, z, ok = qp_root(*equation, 0, settings)
    assert ok and abs(x - want[0]) < 1e-9 and abs(z - want[1]) < 1e-5


def test_a_left_out_pole_close_to_the_quasiparticle():
    """A weak pole 0.15 mHa above the root the others give splits that root in two. The start, which leaves the pole out, is
    the root without it, and that lies on the pole's side with the larger of the two, so Newton ends on that one."""
    settings, (e, w, ca, al) = Numerics().pbc_dlin, with_weak_poles('satellite at the level', 1)
    without = root_from_every_pole(e, w, ca, al, settings)
    at, c, a = amplitudes([(5e-8, without[0] + 1.5e-4)])
    equation = e, np.append(w, at), np.concatenate([ca, c]), np.concatenate([al, a])
    residue = 2.0 * (equation[3][:, 0] * equation[2][:, 0].conj()).real
    assert at[0] not in pbc_dlin._strongest_poles(residue, equation[1], e[0])[1]
    want = root_from_every_pole(*equation, settings)
    assert want[2] and without[1] > 0.85 and 0.5 < want[1] < 0.7
    x, z, ok = qp_root(*equation, 0, settings)
    assert ok and abs(x - want[0]) < 1e-9 and abs(z - want[1]) < 1e-5


def test_the_start_leaves_poles_out_only_beyond_the_limit():
    n, eta = pbc_dlin.PBC_DLIN_START_POLES, pbc_dlin.PBC_DLIN_START_BROADENING
    residue, w = np.linspace(1e-4, 1e-3, n + 1) * (-1.0) ** np.arange(n + 1), np.linspace(-1.0, 1.0, n + 1)
    strong, at, level = pbc_dlin._strongest_poles(residue[:n], w[:n], 0.1)
    assert np.array_equal(strong, residue[:n]) and np.array_equal(at, w[:n]) and level == 0.1
    strong, at, level = pbc_dlin._strongest_poles(residue, w, 0.1)
    assert np.array_equal(strong, residue[1:]) and np.array_equal(at, w[1:])
    assert abs(level - 0.1 - 1e-4 * 1.1 / (1.1 ** 2 + eta ** 2)) < 1e-14


def test_a_weak_pole_on_the_level_does_not_shift_the_start():
    residue, w = np.full(pbc_dlin.PBC_DLIN_START_POLES + 1, 1e-3), np.linspace(1.0, 2.0, pbc_dlin.PBC_DLIN_START_POLES + 1)
    residue[0], w[0] = 1e-7, 1e-9
    strong, at, level = pbc_dlin._strongest_poles(residue, w, 0.0)
    assert np.array_equal(at, w[1:]) and np.array_equal(strong, residue[1:]) and abs(level) < 1e-5


def test_a_second_start_that_ends_lower_leaves_the_first_root(monkeypatch):
    """The second start is put beside the satellite near 1.04 Ha."""
    settings, e = Numerics().pbc_dlin, np.zeros(1)
    w, ca, al = amplitudes(POLES['satellite at the level'][0])
    first, other = (pbc_dlin._newton_root(e, w, ca, al, x, np.ones(1, dtype=complex), settings) for x in (0.0, 1.05))
    assert other[2] and 0.0 < other[1] < first[1] < 0.5
    monkeypatch.setattr(pbc_dlin, 'find_qp_root', lambda *args, **kwargs: SimpleNamespace(w=1.05))
    assert qp_root(e, w, ca, al, 0, settings) == first[:3]


def test_a_strong_pole_of_another_level_does_not_hide_the_quasiparticle():
    """A pole of the second level alone, 5e-6 Ha above the root of the first."""
    w, ca, al = amplitudes(POLES['satellite at the level'][0])
    want = max((r for r in every_root(np.zeros(1), w, ca, al) if 0 < r[1] <= 1), key=lambda r: r[1])
    other = np.sqrt(0.005) * np.array([[0.0, 1.0]], dtype=complex)
    ca, al = (np.concatenate([np.pad(c, ((0, 0), (0, 1))), other]) for c in (ca, al))
    x, z, ok = qp_root(np.array([0.0, 0.3]), np.append(w, want[0] + 5e-6), ca, al, 0, Numerics().pbc_dlin)
    assert ok and abs(x - want[0]) < 1e-9 and abs(z - want[1]) < 1e-5


def test_two_levels_on_one_root_are_flagged(monkeypatch):
    calc = KPointDlinGWGammaInf(mean_field(lih_chain(), [1, 1, 1], None))
    F, flags = calc.static_fock(), []
    solve = pbc_dlin.qp_root
    monkeypatch.setattr(pbc_dlin, 'qp_root', lambda e, w, ca, al, j, settings: solve(e, w, ca, al, 0, settings))
    with collecting(flags), pytest.warns(pbc_dlin.PeriodicQPSharedRoot):
        calc.qp_energies(0, F[0], 1, 1)
    assert [f['flag'] for f in flags] == ['pbc_dlin_qp_shared_root']


def test_degenerate_levels_share_no_root():
    """Two equal levels, each with a pole of its own at the same energy: one energy, two eigenvectors."""
    e, w, ca = np.zeros(2), np.ones(2), np.sqrt(0.02) * np.eye(2, dtype=complex)
    x, z, ok = (np.array(part) for part in zip(*(qp_root(e, w, ca, ca, j, Numerics().pbc_dlin) for j in range(2))))
    assert ok.all() and abs(x[0] - x[1]) < 1e-10
    assert not pbc_dlin.shared_roots(e, w, ca, ca, x, z, ok).any()


def test_a_level_without_a_quasiparticle_is_flagged(monkeypatch):
    """Two poles split the weight of a level into three equal parts."""
    w, amplitude = np.array([-0.1, 0.1]), np.full((2, 1), np.sqrt(0.005), dtype=complex)
    split = qp_root(np.zeros(1), w, amplitude, amplitude, 0, Numerics().pbc_dlin)
    assert split[2] and abs(split[1] - 1.0 / 3.0) < 1e-6
    calc = KPointDlinGWGammaInf(mean_field(lih_chain(), [1, 1, 1], None))
    F, flags = calc.static_fock(), []
    with collecting(flags):
        calc.qp_energies(0, F[0], 1, 1)
    assert flags == []
    monkeypatch.setattr(pbc_dlin, 'qp_root', lambda *args: split)
    with collecting(flags), pytest.warns(pbc_dlin.PeriodicQPLowWeight, match='was found'):
        calc.qp_energies(0, F[0], 1, 0)
    assert [f['flag'] for f in flags] == ['pbc_dlin_qp_low_weight']


def pruned_silicon(threshold):
    """KRHF of Si on 3x1x1 in the eigenvectors of S above `threshold`, padded with 1e30 Ha placeholders and zero orbitals."""
    cell = gto.M(a=2.715 * (np.ones((3, 3)) - np.eye(3)), atom='Si 0 0 0; Si 1.3575 1.3575 1.3575',
                 basis='gth-szv', pseudo='gth-pade', verbose=0)
    mf = scf.KRHF(cell, cell.make_kpts([3, 1, 1]), exxdiv=None).density_fit()
    mf.conv_tol, mf.conv_tol_grad = 1e-11, 1e-7

    def orthogonalizer(s):
        e, v = np.linalg.eigh(s)
        return v[:, e > threshold] / np.sqrt(e[e > threshold])

    def eigh(h, s, overwrite=False, x=None):
        x = orthogonalizer(s) if x is None else x
        e, c = np.linalg.eigh(x.conj().T @ h @ x)
        return e, x @ c

    mf._eigh = eigh
    mf.check_linear_dependency = lambda s, verbose=None: [orthogonalizer(sk) for sk in s]
    mf.kernel()
    nao = cell.nao_nr()
    mf.mo_occ = np.array([np.pad(f, (0, nao - len(f))) for f in mf.mo_occ])
    mf.mo_energy = np.array([np.pad(e, (0, nao - len(e)), constant_values=1e30) for e in mf.mo_energy])
    mf.mo_coeff = np.array([np.pad(c, ((0, 0), (0, nao - c.shape[1]))) for c in mf.mo_coeff])
    return mf


def test_the_placeholders_of_a_pruned_basis_are_no_levels():
    mf = pruned_silicon(0.27)                        # one of 8 orbitals goes at every k-point
    calc = KPointDlinGWGammaInf(mf, exxdiv=None)
    assert calc.dfints.nmo == 7
    want = np.asarray(mf.mo_energy)[:, :7]
    assert np.abs(np.sort(calc.start.mo_energy, axis=1) - want).max() < 1e-5
    assert calc.qp_energies(0, calc.static_fock()[0], 2, 2)[3].all()


def test_another_number_of_orbitals_at_every_k_point_is_refused():
    kept = SimpleNamespace(mo_energy=[np.arange(4.0), np.append(np.arange(3.0), 1e30)], mo_coeff=[np.eye(4), np.diag([1.0, 1.0, 1.0, 0.0])],
                           mo_occ=[np.array([2.0, 0.0, 0.0, 0.0])] * 2)
    with pytest.raises(ValueError, match='between 3 and 4 orbitals'):
        semicanonical_kpts(kept, None)


def test_an_unrestricted_reference_is_refused():
    two = SimpleNamespace(mo_energy=np.zeros((2, 3, 4)), mo_coeff=np.zeros((2, 3, 4, 4)), mo_occ=np.zeros((2, 3, 4)))
    with pytest.raises(ValueError, match='restricted k-point reference'):
        semicanonical_kpts(two, None)


@pytest.mark.parametrize('per_orbital', [None, 1000])       # 1000: the subspace route falls back to the pair space
def test_the_bse_is_handed_its_levels(monkeypatch, per_orbital):
    """The levels hold the Madelung constant by choice, so no default of `build_bse_matrices` may pick them."""
    build, seen = pbc_dlin.build_bse_matrices, []

    def strict(dfints, q, W_all, *, mo_energy):
        seen.append(np.array_equal(mo_energy, dfints.mo_energy))
        return build(dfints, q, W_all, mo_energy=mo_energy)

    for module in (pbc_dlin, pbc_riccati):
        monkeypatch.setattr(module, 'build_bse_matrices', strict)
    KPointDlinGWGammaInf(mean_field(lih_chain(), [1, 1, 3], None), numerics=Numerics(pbc_dlin={'per_orbital': per_orbital}))
    assert seen and all(seen)


def frontier_gap(calc):
    """Smallest quasiparticle gap on the mesh (eV)."""
    F = calc.static_fock()
    levels = np.array([calc.qp_energies(k, F[k], 2, 2, n_solve=1)[1] for k in range(calc.dfints.nkpts)])
    return HARTREE_TO_EV * (levels[:, 1].min() - levels[:, 0].max())


def test_update_without_a_density_correction_returns_the_hartree_fock_start():
    calc = KPointDlinGWGammaInf(mean_field(lih_chain(), (1, 1, 3), None))
    calc.dD = [np.zeros_like(d) for d in calc.dD]
    new = calc.updated_start()
    assert np.abs(new.mo_energy - calc.start.mo_energy).max() < 1e-7
    assert max(np.abs(f).max() for f in new.f_ov) < 1e-6
    for k, minus in enumerate(calc.minus):
        assert np.abs(new.mo_coeff[k] - new.mo_coeff[minus].conj()).max() < 1e-12


def test_updates_remove_the_dependence_on_the_mean_field():
    gaps = []
    for xc in (None, 'pbe'):
        mf = mean_field(lih_chain(), (1, 1, 3), xc)
        calc = KPointDlinGWGammaInf(mf)
        row = [frontier_gap(calc)]
        for _ in range(4):
            calc = KPointDlinGWGammaInf(mf, start=calc.updated_start())
            row.append(frontier_gap(calc))
        gaps.append(row)
    spread = np.abs(np.subtract(*gaps))
    print('gaps (eV)', gaps, 'spread', spread)
    assert spread[-1] < 1e-3 * spread[0]          # each update divides the spread by about 12


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-s']))
