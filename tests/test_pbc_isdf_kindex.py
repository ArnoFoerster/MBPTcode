"""Which k-point the second factor sits at, in the two sums over the mesh.

The polarizability's k-sum (pbc_isdf_rpa) and the self-energy's q-sum
(pbc_isdf_gw) have one form, a product of a factor at the summed point and one
at the sum of the two points:

    Pi^q    = sum_k Go^k * Gv^{k+q}
    Sigma^k = sum_q Wt^q * G^{k+q}

so one FFT routine does both. Two kinds of check:

  1. index algebra: the FFT against the direct sum, on random arrays with the
     index maps of a real cell. It says that the two agree, and nothing about
     which index is the right one.
  2. the physical index: an interpolation point r_mu and its periodic image
     r_mu + R are the same point of the crystal, so Sigma_c cannot depend on
     which of them the factorization uses. The factors do depend on it, by the
     phases e^{+ik.R} (orbitals, G^k) and e^{-iq.R} (V^q, Wt^q), and these
     cancel in <n|Sigma^k|n> only when the momenta of the product add up to k.

On a mesh with one or two points per direction every k-point is its own
inverse, k+q and k-q are the same point, and no test can tell them apart. The
meshes here have three or four points in some direction.
"""
import os
import sys

import numpy as np
import pytest
from pyscf.pbc import gto

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.Base.utils.grids.grids import gauss_legendre_grid, minimax_time_grid
from src.SingleReference.Periodic import pbc_isdf_gw as gw
from src.SingleReference.Periodic.pbc_integrals import get_momentum_transfer_map
from src.SingleReference.Periodic.pbc_isdf import (collocation_kpts, coulomb_matrix_q,
                                                   interpolating_vectors_q,
                                                   kpoint_minus_map,
                                                   select_points_cholesky_kpts,
                                                   uniform_grid)
from src.SingleReference.Periodic.pbc_isdf_rpa import (polarizability_q_frequency,
                                                       polarizability_tau,
                                                       polarizability_tau_all_q_fft)

# Meshes on which k+q != k-q.
CHIRAL_MESHES = [[3, 1, 1], [2, 3, 1], [3, 3, 1], [4, 1, 1]]
# Meshes on which every k-point is its own inverse.
BLIND_MESHES = [[1, 1, 1], [2, 1, 1], [2, 2, 1], [2, 2, 2]]

NPTS = 6


def _cell():
    cell = gto.Cell()
    cell.atom = 'H 0 0 0; H 0 0 1.4'
    cell.a = np.diag([3.0, 3.0, 2.8])
    cell.basis, cell.pseudo, cell.verbose = 'gth-szv', 'gth-pade', 0
    cell.mesh = [15, 15, 15]
    cell.build()
    return cell


def _maps(kmesh):
    """(kplus, kminus) from a real cell -- no SCF, the maps are pure geometry."""
    cell = _cell()
    kpts = cell.make_kpts(kmesh)
    return (get_momentum_transfer_map(cell, kpts), kpoint_minus_map(cell, kpts))


def _payload(nk, seed):
    rng = np.random.default_rng(seed)
    shape = (nk, NPTS, NPTS)
    a = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    b = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    return a, b


@pytest.mark.parametrize('kmesh', BLIND_MESHES)
def test_the_two_maps_coincide_on_a_self_inverse_mesh(kmesh):
    """With one or two points per direction k+q and k-q are the same point."""
    kplus, kminus = _maps(kmesh)
    assert np.array_equal(kplus, kminus), kmesh


@pytest.mark.parametrize('kmesh', CHIRAL_MESHES)
def test_maps_differ_where_it_matters(kmesh):
    """On these meshes k+q != k-q, so the rest of the file is not a tautology."""
    kplus, kminus = _maps(kmesh)
    assert not np.array_equal(kplus, kminus), kmesh
    # kminus is still the row-wise inverse permutation of kplus.
    nk = kplus.shape[0]
    for q in range(nk):
        assert np.array_equal(kminus[q, kplus[q]], np.arange(nk))


@pytest.mark.parametrize('kmesh', CHIRAL_MESHES)
def test_polarizability_fft_matches_the_direct_sum(kmesh):
    """sum_k Go^k * Gv^{k+q}: FFT == direct k-sum, at machine precision."""
    kplus, _ = _maps(kmesh)
    nk = kplus.shape[0]
    Go, Gv = _payload(nk, seed=1)

    fft = polarizability_tau_all_q_fft(Go, Gv, kmesh)
    direct = np.asarray([polarizability_tau(Go, Gv, kplus, q) for q in range(nk)])
    dev = np.abs(fft - direct).max() / np.abs(direct).max()
    assert dev < 1e-13, (kmesh, dev)


@pytest.mark.parametrize('kmesh', CHIRAL_MESHES)
def test_self_energy_fft_matches_the_direct_sum(kmesh):
    """sum_q Wt^q * G^{k+q}: FFT == direct q-sum, at machine precision."""
    kplus, _ = _maps(kmesh)
    nk = kplus.shape[0]
    G, Wt = _payload(nk, seed=2)

    fft = polarizability_tau_all_q_fft(Wt, G, kmesh)
    direct = np.asarray([gw.self_energy_tau_direct(G, Wt, kplus, k) for k in range(nk)])
    dev = np.abs(fft - direct).max() / np.abs(direct).max()
    assert dev < 1e-13, (kmesh, dev)


def test_fft_refuses_a_mesh_of_another_size():
    a, b = _payload(4, seed=3)
    with pytest.raises(ValueError, match='regular mesh'):
        polarizability_tau_all_q_fft(a, b, [2, 2, 2])


def _factors(cell, kpts, Phi, points):
    """(X, V) for given interpolation points. The rows of Phi beyond the
    uniform grid are points outside it."""
    coords, weight = uniform_grid(cell)
    kminus = kpoint_minus_map(cell, kpts)
    V = [coulomb_matrix_q(cell,
                          interpolating_vectors_q(Phi, kminus, q, points)[:, :len(coords)],
                          coords, weight, kpts[q]) for q in range(len(kpts))]
    return [P[points] for P in Phi], V


@pytest.mark.parametrize('kmesh', [[3, 1, 1], [3, 3, 1]])
def test_sigma_does_not_depend_on_the_image_of_an_interpolation_point(kmesh):
    """Sigma_c with one interpolation point r_mu, and with r_mu + R instead.

    Both routes, for a state at a k-point that is not its own inverse. The
    orbitals are the Bloch functions of the basis and the energies are made up,
    different at every k: the statement holds for any of them.
    """
    cell = _cell()
    kpts = cell.make_kpts(kmesh)
    nk, kn, states = len(kpts), len(kpts) - 1, [0, 1]
    kplus = get_momentum_transfer_map(cell, kpts)
    assert kplus[kn, kn] != 0                       # kn is not its own inverse
    coords, _ = uniform_grid(cell)
    mo = [np.eye(cell.nao_nr())] * nk
    Phi = collocation_kpts(cell, coords, mo, kpts)
    points = select_points_cholesky_kpts(Phi, 4)[0]

    # the image of the first point, one lattice vector away along the first
    # axis, as an additional row
    R = cell.lattice_vectors()[0]
    phase = np.exp(1j * (kpts @ R))
    Phi = [np.vstack([P, phase[k] * P[points[:1]]]) for k, P in enumerate(Phi)]
    there = collocation_kpts(cell, coords[points[:1]] + R, mo, kpts)
    for k in range(nk):
        assert np.abs(there[k] - Phi[k][-1:]).max() < 1e-3 * np.abs(there[k]).max()
    image = points.copy()
    image[0] = len(coords)

    e = np.array([[-0.30 - 0.02 * k, 0.30 + 0.03 * k] for k in range(nk)])
    f = np.array([[2.0, 0.0]] * nk)
    mu, beta = 0.0, 100.0
    rW, rS = gw.self_energy_fit_ranges_k(e, f, mu)
    omega_in = gauss_legendre_grid(8, w0=0.5 * rW[0])[0]
    tau = 0.5 * minimax_time_grid(6, *rS)[0]
    wmax = gw.self_energy_range_k(e, f, rW[1], mu)
    nuB = gw.bosonic_sampling(beta, wmax)

    def sigma(pts, **kw):
        X, V = _factors(cell, kpts, Phi, pts)
        t0 = gw.sigma_c_diag_thc(
            X, V, lambda q: polarizability_q_frequency(X, e, f, kplus, q, omega_in),
            e, f, kmesh, kn, states, omega_in, np.array([0.2, 1.0]), tau, mu=mu,
            ranges=(rW, rS), **kw)
        mats = gw.sigma_c_matsubara_thc(
            X, V, lambda q: polarizability_q_frequency(X, e, f, kplus, q, nuB),
            e, f, kmesh, beta, wmax, kn, states, mu=mu, **kw)[0]
        return {'T = 0': t0, 'Matsubara': mats}

    ref, moved = sigma(points), sigma(image)
    dev = {r: np.abs(moved[r] - ref[r]).max() / np.abs(ref[r]).max() for r in ref}
    assert max(dev.values()) < 1e-8, f'Sigma_c depends on the image: {dev}'

    direct = sigma(points, use_fft=False, kplus=kplus)
    for r in ref:
        assert np.abs(direct[r] - ref[r]).max() < 1e-10 * np.abs(ref[r]).max(), r


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-s']))
