"""The q -> 0 head of the screened interaction of a slab with a gap (`pbc_slab_limit.SlabHeadLimit`).

Without electronic structure:
  * h for a layer of polarizability a is what the screened interaction of a thin polarizable sheet, known in closed form in
    real space, has at the periodic images of the mesh: for square and hexagonal cells, from weak to strong screening;
  * a polarizability that depends on the direction, against its lattice sum;
  * a polarizability that comes out negative at any frequency is refused;
  * no polarizability, no head; complete screening takes the whole constant of the bare interaction;
  * the coefficients of a come back from the inverse dielectric function they give, alone and beside a dielectric, and
    do not depend on where the walls of an empty side of the cavity are put.

On a layer of H2, bonds along the normal and in the plane:
  * the static polarizability in interpolation points is that of the density-fitted integrals;
  * the self-energy of either grid gains the convolution of the head with the level;
  * the levels move together, by less than half of the head each;
  * in the BSE, alone and beside a dielectric, the head is one constant on the diagonal of A and nothing in B, and
    the dielectric leaves less of it;
  * a slab run without the head raises the flag of its route, and none with it;
  * without head=True nothing of it is touched; wrong kernels, exchanges, metals and the spectral route are refused.
"""
import functools
import os
import sys
import warnings
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf.pbc import gto, scf
from scipy.special import struve, y0

from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import PBC_SCGW_HEAD_SHELLS
from src.Base.utils.grids.grids import gauss_legendre_grid, minimax_time_grid
from src.SingleReference.Periodic import pbc_isdf_gw as gw
from src.SingleReference.Periodic import pbc_self_energy as pse
from src.SingleReference.Periodic.pbc_bse_operator import KPointBSE
from src.SingleReference.Periodic.pbc_casida import (PeriodicHeadMissing, build_bse_matrices,
                                                     build_static_W_all_Q, warn_of_missing_head)
from src.SingleReference.Periodic.pbc_damped_integrals import build_dfintegrals_coulG
from src.SingleReference.Periodic.pbc_head import (SlabPolarizabilityHead, one_shot_head, polarizability_head,
                                                   with_static_head)
from src.SingleReference.Periodic.pbc_integrals import PBCDFIntegrals, zero_transfer
from src.SingleReference.Periodic.pbc_isdf import build_isdf_kpts
from src.SingleReference.Periodic.pbc_isdf_rpa import polarizability_q_frequency
from src.SingleReference.Periodic.pbc_slab_limit import SlabHeadLimit, make_coulG_slab
from src.SingleReference.Periodic.pbc_smallq import inplane_cell_area
from src.SingleReference.Periodic.pbc_solvent_screening import (SlabDielectricEnvironment, build_dfintegrals_screened,
                                                                reaction_kernel_mixed)

KMESH = [2, 2, 1]


def layer(sides=(8.0, 8.0), hexagonal=False, z=0.0):
    a = np.diag([*sides, 40.0])
    if hexagonal:
        a[1] = -0.5 * sides[0], 0.5 * np.sqrt(3.0) * sides[0], 0.0
    return gto.M(atom=[('He', (0.0, 0.0, z))], a=a, unit='B', basis={'default': [[0, [1.0, 1.0]]]}, dimension=2,
                 mesh=[11, 11, 61], spin=0, verbose=0)


def limit(cell, env=None, kmesh=KMESH):
    return SlabHeadLimit(cell, cell.make_kpts(kmesh), PBC_SCGW_HEAD_SHELLS, env)


def images(cell, reach):
    """In-plane lattice vectors of the four cells of the mesh, zero left out, shorter than reach."""
    a = 2.0 * cell.lattice_vectors()[:2, :2]
    n = np.arange(-reach, reach + 1)
    R = (n[:, None, None] * a[0] + n[None, :, None] * a[1]).reshape(-1, 2)
    length = np.linalg.norm(R, axis=1)
    far = 0.8 * reach * np.linalg.norm(a, axis=1).min()
    return R[(length > 0) & (length < far)], far, abs(np.linalg.det(a))


@pytest.mark.parametrize('hexagonal', [False, True])
@pytest.mark.parametrize('a', [0.05, 1.0, 5.0])
def test_the_head_is_that_of_a_polarizable_sheet(a, hexagonal):
    """2 pi/(k (1 + r k)) is (pi/2r) [H_0(R/r) - Y_0(R/r)] in real space, r = 2 pi a, and

        h = -(2 pi)^2 a/(N A) - sum'_R [W(R) - 1/R]

    by Poisson's formula. W - 1/R -> -r^2/R^3."""
    cell = layer(hexagonal=hexagonal)
    R, far, size = images(cell, 300)
    R, r = np.linalg.norm(R, axis=1), 2.0 * np.pi * a
    x = R / r
    near = x < 50.0
    change = -(1.0 / x ** 2 - 9.0 / x ** 4 + 225.0 / x ** 6) / R
    change[near] = np.pi / (2.0 * r) * (struve(0, x[near]) - y0(x[near])) - 1.0 / R[near]
    want = -2.0 * np.pi * r / size - np.sum(change) + 2.0 * np.pi * r ** 2 / (size * far)
    got = limit(cell).head(np.array([[a]]))[0]
    print(f'  a {a}, hexagonal {hexagonal}: h {got:.6f}, sheet {want:.6f} Ha')
    assert got == pytest.approx(want, rel=3e-3)


def test_a_direction_dependent_polarizability():
    """To first order in a the head is -(2 pi)^2/(N A) times a_0 + a_1 (N A/pi) sum'_R R.E.R/R^4."""
    cell = layer(sides=(8.0, 5.0))
    own = limit(cell)
    assert len(own.tensors) == 1
    R, far, size = images(cell, 400)
    length = np.linalg.norm(R, axis=1)
    smooth = np.exp(-(4.0 * length / far) ** 2)
    lattice = size / np.pi * np.sum(smooth * np.einsum('ni,ij,nj->n', R, own.tensors[0][:2, :2], R) / length ** 4)
    a = 1e-4 * np.array([[1.0, 1.0], [0.0, 1.0]])
    got = own.head(a) * size / (-(2.0 * np.pi) ** 2 * 1e-4)
    got[1] -= got[0]
    print(f'  a_0 {got[0]:.5f}, a_1 {got[1]:.5f}, lattice sum {lattice:.5f}')
    assert got[0] == pytest.approx(1.0, abs=2e-3)
    assert abs(lattice) > 0.1 and got[1] == pytest.approx(lattice, abs=2e-3)


def test_nothing_screened_and_everything_screened():
    own = limit(layer())
    assert own.head(np.zeros((1, 3))).tolist() == [0.0, 0.0, 0.0]
    assert own.head(np.array([[1e6]]))[0] == pytest.approx(-own.slab.constant, rel=2e-3)
    ratio, h = own.static(np.array([1.0]))
    assert 0.0 < ratio < 1.0 and h == pytest.approx((ratio - 1.0) * own.slab.constant)
    with pytest.raises(RuntimeError, match='too coarse'):
        own.static(np.array([-0.1]))
    narrow = limit(layer(sides=(8.0, 5.0)))
    with pytest.raises(RuntimeError, match='too coarse'):
        narrow.static(np.array([1.0, 2.0]))


def test_a_negative_polarizability_is_refused_at_every_frequency():
    """The first frequency is right; beyond it a slightly negative a would put a pole into the average."""
    own, narrow = limit(layer()), limit(layer(sides=(8.0, 5.0)))
    for bad in (-1e-3, -1e-7, np.nan):
        with pytest.raises(RuntimeError, match='too coarse'):
            own.head(np.array([[1.0, 0.5, bad]]))
    with pytest.raises(RuntimeError, match='too coarse'):
        narrow.head(np.array([[1.0, 0.1], [0.5, 0.2]]))
    h = own.head(np.array([[1.0, 0.5, -1e-14]]))
    assert h[0] < h[1] < 0.0 and h[2] == 0.0


def surrounded(cell, bottom=8.0):
    """A dielectric above, 6 bohr from z = 0; nothing below, where the cavity ends at -bottom."""
    return SlabDielectricEnvironment(cell, eps_top=4.0, eps_bot=1.0, z_center=0.5 * (6.0 - bottom),
                                     z_half_width=0.5 * (6.0 + bottom), allow_static_eps=True)


@pytest.mark.parametrize('beside', [False, True])
def test_the_polarizability_comes_back_from_the_transfers(beside):
    cell = layer(sides=(8.0, 7.0), z=1.0)
    env = surrounded(cell) if beside else None
    own = limit(cell, env, kmesh=[4, 4, 1])
    want, bend = np.array([[2.0, 0.5], [0.3, -0.1]]), 0.7
    a = 0.0
    for q in own.used:
        length = np.linalg.norm(own.qvec[q])
        F = 2.0 * np.pi / length
        if beside:
            F += reaction_kernel_mixed(env, [length], [1.0], [1.0])[0, 0, 0]
        n = own.qvec[q] / length
        x = F * length ** 2 * (want[0] + want[1] * (n @ own.tensors[0] @ n) + bend * length ** 2)
        assert own.coulomb[q] == pytest.approx(F / inplane_cell_area(cell))
        a = a + own.share(q, -x / (1.0 + x))
    assert np.abs(a - want).max() < 1e-9


def test_an_empty_side_of_the_cavity_does_not_move_the_head():
    """F is taken at the atoms: the middle of the cavity would do as well in the limit of a fine mesh only."""
    cell = layer()
    near, wide = (limit(cell, surrounded(cell, bottom)).head(np.array([[0.1]]))[0] for bottom in (6.0, 12.0))
    alone = limit(cell).head(np.array([[0.1]]))[0]
    print(f'  h {near:.6f}, {wide:.6f} Ha; without a dielectric {alone:.6f}')
    assert near == pytest.approx(wide, rel=1e-10)
    # the same slab, its atoms given in the next cell along the normal
    below, across = (limit(c, surrounded(c)).head(np.array([[0.1]]))[0] for c in (layer(z=-1.0), layer(z=39.0)))
    assert below == pytest.approx(across, rel=1e-10) and below != pytest.approx(near, rel=1e-3)
    assert alone < 1.1 * near < 0.0


# --- a layer of H2 -----------------------------------------------------------

BONDS = {'normal': 'H 0 0 -0.7; H 0 0 0.7', 'in the plane': 'H -0.7 0 0; H 0.7 0 0'}


@functools.lru_cache(maxsize=None)
def solved(bond):
    """(mean field, slab kernel, fitted integrals) of the layer."""
    cell = gto.M(a=np.diag([7.5, 7.5, 30.0]), unit='B', atom=BONDS[bond], basis='gth-dzvp', pseudo='gth-pade', dimension=2,
                 mesh=[21, 21, 81], verbose=0)
    mf = scf.KRHF(cell, cell.make_kpts(KMESH), exxdiv='ewald')
    mf.conv_tol = 1e-10
    mf.kernel()
    assert mf.converged
    kernel = make_coulG_slab(cell, KMESH)
    return mf, kernel, build_dfintegrals_coulG(mf, kernel)


@functools.lru_cache(maxsize=None)
def interpolated(bond, points=12):
    """points: interpolation points per orbital. The products of a transfer span 2 nmo of them, 2 (nmo + 1) at zero."""
    mf, kernel, d = solved(bond)
    X, V, _ = build_isdf_kpts(mf.cell, [np.asarray(c) for c in mf.mo_coeff], d.kpts, points * d.nmo, coulG_fn=kernel)
    head = polarizability_head(mf.cell, d.kpts, mf.mo_coeff, d.mo_occ, d.kconserv_pair, PBC_SCGW_HEAD_SHELLS)

    def Pi(freqs, on=True):
        return lambda q: polarizability_q_frequency(X, d.mo_energy, d.mo_occ, d.kconserv_pair, q, freqs,
                                                    plane_wave=head.plane_wave(q) if on else None)

    return X, V, head, Pi


def head_at(bond, freqs, points=12):
    _, V, head, Pi = interpolated(bond, points)
    return head.total(sum(gw._screened_and_head(V[q], Pi(freqs)(q), q, head)[1] for q in head.used))


def fitted_head(d, head):
    """(eps^-1, h) from the response of the fitted integrals to the plane wave, solved in the space of the pairs."""
    a = 0.0
    for q in head.used:
        kq = d.kconserv_pair[q]
        pairs = [(k, i, c) for k in range(d.nkpts) for i in range(d.nocc[k]) for c in range(d.nocc[kq[k]], d.nmo)]
        L = np.array([d.Lblock(k, kq[k])[:, i, c] for k, i, c in pairs]).T
        p = np.sqrt(head.coulomb[q]) * np.array([head.plane_wave(q)[k][i, c] for k, i, c in pairs])
        chi = np.array([-4.0 / d.nkpts / (d.mo_energy[kq[k], c] - d.mo_energy[k, i]) for k, i, c in pairs])
        response = np.linalg.solve(np.eye(len(pairs)) - chi[:, None] * (L.conj().T @ L), chi * p.conj())
        a = a + head.limit.share(q, (p @ response).real)
    return head.limit.static(a)


@pytest.mark.parametrize('bond', BONDS)
def test_the_static_head_is_that_of_the_fitted_integrals(bond):
    """Both are approximations of the same integrals. 12 points per orbital are half of what the products span, so 24 are
    compared. A fit makes the repulsion of the pairs too small, so its h is too large."""
    mf, kernel, d = solved(bond)
    _, V, head, Pi = interpolated(bond, 24)
    assert isinstance(head, SlabPolarizabilityHead) and len(head.limit.tensors) == (bond != 'normal')
    want = fitted_head(d, head)
    assert one_shot_head(d, 'ewald').static_limit() == pytest.approx(want, rel=1e-8)
    few, got = (head_at(bond, np.array([0.0]), points)[0] for points in (12, 24))
    ratio = head.inverse_at_zero(Pi([0.0]), V)
    print(f'  {bond}: h in points {few:.7f} (12), {got:.7f} (24); fitted {want[1]:.7f} Ha; '
          f'eps^-1 {ratio:.4f}')
    assert got < -1e-3 and got == pytest.approx(want[1], rel=5e-3)
    assert ratio == pytest.approx(want[0], abs=2e-3)


@pytest.mark.parametrize('bond', BONDS)
def test_both_grids_give_the_self_energy_of_the_head(bond):
    """-(1/2 pi) int d nu h(i nu) / (i w + i nu + mu - e) for a level e.

    The integrand has a peak of width |mu - e| at |nu| = |w|, which no fixed grid of nu resolves at the highest Matsubara
    frequencies, where its points are further apart. So c/(nu^2 + s^2) with the value of h at |w| is taken off there and
    its integral, -c/(2 s) / (z + s sign(mu - e)) with z = i w + mu - e, added in closed form."""
    _, _, d = solved(bond)
    X, V, head, Pi = interpolated(bond)
    e, f, k = d.mo_energy, d.mo_occ, 1
    n = d.nocc[0]
    mu = 0.5 * (e[:, n - 1].max() + e[:, n].min())
    rW, rS = gw.self_energy_fit_ranges_k(e, f, mu)
    inner, tau = gauss_legendre_grid(64, w0=0.5 * rW[0])[0], 0.5 * minimax_time_grid(18, *rS)[0]
    outer, beta = np.array([-2.0, -0.4, 0.4, 2.0]), 300.0
    top = gw.self_energy_range_k(e, f, rW[1], mu)
    bosonic = gw.bosonic_sampling(beta, top)
    nu, weight = gauss_legendre_grid(200, w0=0.5 * rW[0])
    h, s = head_at(bond, nu), e[:, n].min() - e[:, n - 1].max()
    found = {}
    for on in (False, True):
        term = head if on else None
        found['minimax', on] = gw.sigma_c_diag_thc(X, V, Pi(inner, on), e, f, KMESH, k, [n - 1, n], inner, outer, tau, mu=mu,
                                                   ranges=(rW, rS), head=term)
        found['matsubara', on], fermionic = gw.sigma_c_matsubara_thc(X, V, Pi(bosonic, on), e, f, KMESH, beta, top, k,
                                                                     [n - 1, n], mu=mu, head=term)
    for grid, w in (('minimax', outer), ('matsubara', fermionic)):
        c = head_at(bond, np.abs(w)) * (w ** 2 + s ** 2)
        for i, level in enumerate((n - 1, n)):
            z = 1j * w[:, None] + mu - e[k, level]
            smooth = 2.0 * z / (z ** 2 + nu ** 2) * (h - c[:, None] / (nu ** 2 + s ** 2))
            want = -smooth @ weight / (2.0 * np.pi) - c / (2.0 * s * (z[:, 0] + s * np.sign(mu - e[k, level])))
            off = np.abs(found[grid, True][i] - found[grid, False][i] - want).max()
            print(f'  {bond}, {grid}, level {level}: head {np.abs(want).max():.3e}, difference {off:.1e} Ha')
            assert off < 1e-3 * np.abs(want).max()


def test_the_head_closes_part_of_the_gap():
    mf, kernel, d = solved('normal')
    n, h = d.nocc[0], head_at('normal', np.array([0.0]))[0]
    run = functools.partial(gw.qp_energy_thc, mf.cell, mf, 12 * d.nmo, states=[n - 1, n], ntau=18, coulG_fn=kernel)
    bare, (got, diag) = run(), run(head=True, return_diagnostics=True)
    moved = (got - bare) * [1.0, -1.0] / (-0.5 * h)
    print(f'  h {h:.5f} Ha, eps^-1 {diag["eps_inverse"]:.4f}, the levels move by {moved} of half of it')
    assert np.all((0.3 < moved) & (moved < 1.0))
    x = pse.get_exchange_minus_vxc(mf, coulG_fn=kernel, kn=0, states=[n - 1, n])
    assert x.exxdiv == 'slab'
    assert np.allclose(run(head=True, exchange_minus_vxc=x[0, [n - 1, n]]), got, atol=1e-6)


def test_the_head_is_refused_where_it_does_not_belong():
    mf, kernel, d = solved('normal')
    run = functools.partial(gw.qp_energy_thc, mf.cell, mf, 12 * d.nmo, states=[0], head=True)
    for other in (None, make_coulG_slab(mf.cell, [3, 3, 1]), lambda cell, q, Gv: kernel(cell, q, Gv)):
        with pytest.raises(ValueError, match='make_coulG_slab'):
            run(coulG_fn=other)
    x = pse.get_exchange_minus_vxc(mf)
    with pytest.raises(ValueError, match='same Coulomb kernel in Sigma_x'):
        run(coulG_fn=kernel, exchange_minus_vxc=x[0, [0]])
    without = mf.copy()
    without.exxdiv = None
    with pytest.raises(ValueError, match="needs one made with exxdiv='ewald'"):
        gw.qp_energy_thc(mf.cell, without, 12 * d.nmo, states=[0], head=True, coulG_fn=kernel)
    filling = d.mo_occ.copy()
    filling[0, :2] = 1.9, 0.1
    with pytest.raises(ValueError, match='partly filled'):
        polarizability_head(mf.cell, d.kpts, mf.mo_coeff, filling, d.kconserv_pair, PBC_SCGW_HEAD_SHELLS)
    with pytest.raises(NotImplementedError, match='qp_energy_thc'):
        pse.qp_energy_g0w0(d, None, 0, 0, head=True)
    with pytest.raises(ValueError, match='one k-point has none'):
        limit(mf.cell, kmesh=[1, 1, 1])


# --- the BSE -----------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def beside_a_dielectric():
    mf = solved('normal')[0]
    return build_dfintegrals_screened(mf, surrounded(mf.cell))


def pairs_of_bands(mf, d):
    """The pairs of the operator as they are, complex: what the operator asks of `KPointPairs`."""
    return SimpleNamespace(shapes=[(int(n), d.nmo - int(n)) for n in d.nocc], mo_coeff=mf.mo_coeff, nocc=int(d.nocc.sum()),
                           nvir=int((d.nmo - d.nocc).sum()), n_ov=int((d.nocc * (d.nmo - d.nocc)).sum()), real_matrix=lambda a: a,
                           against_time_reversal=np.zeros_like)


def test_the_head_is_a_constant_on_the_diagonal_of_the_bse():
    found = []
    for d in (solved('normal')[2], beside_a_dielectric()):
        head, W = one_shot_head(d, 'ewald'), build_static_W_all_Q(d)
        grown, screening, eps_inverse = with_static_head(d, W, head)
        found.append(head.static_limit()[1])
        assert 0.0 < eps_inverse < 1.0
        for q in (zero_transfer(d), 1):
            (A, B), (A_head, B_head) = (build_bse_matrices(*x) for x in ((d, q, W), (grown, q, screening)))
            assert np.abs(A_head - (A - found[-1] * np.eye(len(A)))).max() < 1e-12
            assert np.abs(B_head - B).max() < 1e-12
    print(f'  h {found[0]:.6f}, beside a dielectric {found[1]:.6f} Ha')
    assert found[0] < 1.1 * found[1] < 0.0


@pytest.mark.parametrize('spin', ['singlet', 'triplet'])
def test_the_operator_takes_the_head_and_the_levels_that_belong_to_it(spin):
    mf, _, d = solved('normal')
    pairs, h = pairs_of_bands(mf, d), one_shot_head(d, 'ewald').static_limit()[1]
    got = KPointBSE.from_integrals(d, pairs, spin=spin, head=True)
    bare = KPointBSE.from_integrals(d, pairs, spin=spin, energies=d.mo_energy)
    assert np.array_equal(got.eps, d.mo_energy)
    assert np.abs(got.dense - (bare.dense - h * np.eye(len(bare.dense)))).max() < 1e-12
    other = beside_a_dielectric()
    with pytest.raises(ValueError, match='pass `energies`'):
        KPointBSE.from_integrals(other, pairs, spin=spin, head=True)
    KPointBSE.from_integrals(other, pairs, spin=spin, head=True, energies=d.mo_energy)


def flags_of(call):
    flags = []
    with collecting(flags), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        call()
    return [entry['flag'] for entry in flags if entry['flag'].endswith('no_head')]


def test_a_slab_without_the_head_says_so():
    mf, kernel, d = solved('normal')
    pairs, thc = pairs_of_bands(mf, d), functools.partial(gw.qp_energy_thc, mf.cell, mf, 12 * d.nmo, states=[0], coulG_fn=kernel)
    assert flags_of(lambda: thc()) == ['pbc_gw_no_head'] and flags_of(lambda: thc(head=True)) == []
    assert flags_of(lambda: pse.qp_energy_g0w0(d, pse.solve_rpa_all_q(d), 0, 0)) == ['pbc_gw_no_head']
    for own in (d, beside_a_dielectric()):
        W = build_static_W_all_Q(own)
        assert flags_of(lambda: pse.solve_bse_all_q(own, W, tda=True)) == ['pbc_bse_no_head']
        assert flags_of(lambda: pse.solve_bse_all_q(*with_static_head(own, W, one_shot_head(own, 'ewald'))[:2], tda=True)) == []
        assert flags_of(lambda: KPointBSE.from_integrals(own, pairs, energies=d.mo_energy)) == ['pbc_bse_no_head']
        assert flags_of(lambda: KPointBSE.from_integrals(own, pairs, energies=d.mo_energy, head=True)) == []
    with pytest.warns(PeriodicHeadMissing, match=f'gap is too large.*xi = {kernel.slab_constant:.4g} Ha'):
        warn_of_missing_head('pbc_gw_no_head', mf.cell, mf.kpts, kernel, '')


def test_the_bse_refuses_integrals_without_the_kernel_of_the_slab():
    mf, _, d = solved('normal')
    fitted = PBCDFIntegrals(d.L, d.kconserv_pair, d.mo_energy, d.mo_occ, d.kpts, cell=d.cell, mf=mf)
    with pytest.raises(ValueError, match='make_coulG_slab'):
        KPointBSE.from_integrals(fitted, pairs_of_bands(mf, d), head=True)
    with pytest.raises(NotImplementedError, match='qp_energy_thc'):
        pse.sigma_c_diag(d, pse.solve_rpa_all_q(d), 0, 0, 0.0, head=one_shot_head(d, 'ewald'))


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-s']))
