"""The velocities at the Fermi surface and the Drude weight of a metal slab (`pbc_fermi_velocity`).

* Free electrons in plane waves, folded into the cell, so with crossings and multiplets everywhere, in orbitals mixed at
  random within the multiplets and over a basis that is not orthogonal: speeds |k + G|, and a Drude weight equal to the number of electrons on
  a mesh whose levels at the Fermi surface miss it by far.
* Two bands of different mass that cross at a k-point, in mixed orbitals, also split a little as by a mean field.
* Free electrons in a weak potential: small gaps at the Fermi level, on coarse meshes, against the response to a long wave.
* A lithium layer from density functional theory: speeds against differences of its bands, pair densities at a small q against the velocities
  between its levels, its fit untouched, refusals.

Run: python tests/test_pbc_fermi_velocity.py, or under pytest.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
import scipy.linalg
from pyscf.pbc import dft, gto, scf
from scipy.optimize import brentq

from src.SingleReference.Periodic.pbc_fermi_velocity import (_velocities, fermi_surface_motion, mean_field_matrices,
                                                             motion_of_mean_field)

T = 0.01                                              # Ha


def filled(matrices, kpts, electrons):
    """(levels, orbitals, mu) for that many electrons per cell."""
    e, C = zip(*(scipy.linalg.eigh(h, s) for h, s in zip(*matrices(kpts))))
    e = np.array(e)
    mu = brentq(lambda x: (1.0 - np.tanh((e - x) / (2.0 * T))).sum() / len(kpts) - electrons, e.min(), e.max())
    return e, C, mu


def mesh(b, n):
    return (np.array([(i, j, 0) for i in range(n) for j in range(n)]) / n) @ b


@pytest.mark.parametrize('n', [4, 5])
def test_free_electrons(n):
    b = 2.0 * np.pi / 5.4 * np.array([[1.0, 1.0 / np.sqrt(3.0), 0.0], [0.0, 2.0 / np.sqrt(3.0), 0.0], [0.0, 0.0, 0.1]])
    G = np.array([(i, j, 0) for i in range(-3, 4) for j in range(-3, 4)]) @ b
    rng = np.random.default_rng(1)
    mix = np.eye(len(G)) + 0.2 * rng.normal(size=(len(G),) * 2) / np.sqrt(len(G))

    def basis(k):                                     # on the plane waves, changing with k, so that S and H do
        return mix * (1.0 + 0.3 * k[0] + 0.2 * k[1]) + 4.0j * k[0] * mix[::-1]

    def matrices(kpts):
        H = [basis(k).conj().T @ (0.5 * ((k + G) ** 2).sum(axis=1)[:, None] * basis(k)) for k in kpts]
        return np.array(H), np.array([basis(k).conj().T @ basis(k) for k in kpts])

    def waves(kpts, q):
        return np.array([basis(k).conj().T @ basis(k + q) for k in kpts])

    kpts = mesh(b, n)
    e, C, mu = filled(matrices, kpts, 3.0)
    motion = fermi_surface_motion(matrices, waves, kpts, e, C, mu, T)
    multiplets = 0
    for k, levels, v2 in zip(kpts, e, motion.speed2):
        length2 = ((k + G) ** 2).sum(axis=1)
        order = np.argsort(length2)
        assert np.allclose(levels, 0.5 * length2[order], atol=1e-10)
        start = np.flatnonzero(np.diff(levels, prepend=-1.0) > 1e-6)
        multiplets += (np.diff(start) > 1).sum()
        assert np.allclose(np.add.reduceat(v2, start), np.add.reduceat(length2[order], start), rtol=1e-4, atol=1e-8)
        assert np.allclose(v2, length2[order], rtol=1e-4, atol=1e-8)
    print(f'{n}x{n}: {motion.drude:.4f} electrons, {motion.drude_levels:.3f} from the Fermi surface alone')
    assert multiplets > n
    assert motion.drude == pytest.approx(3.0, rel=3e-3)
    assert abs(motion.drude_levels - 3.0) > 0.5


@pytest.mark.parametrize('T', [0.01, 1e-3])
def test_levels_that_cross_with_different_speeds(T):
    """Two masses, 1 and 4, equal in energy at the k-point, in orbitals that mix them: the speeds are those of the two bands. The same where
    a mean field splits them by 4e-5 Ha, in the mixed orbitals: neither the speeds nor D notice, at room temperature either."""
    turn, found = np.array([[0.6, 0.8j], [0.8j, 0.6]]), []
    for split in (0.0, 4e-5):
        def matrices(kpts):
            k2 = (np.asarray(kpts) ** 2).sum(axis=1)
            apart = turn @ np.diag([-0.5 * split, 0.5 * split]) @ turn.conj().T
            return np.array([np.diag([0.5 * x, 0.125 * x + 0.06]) + apart for x in k2]), np.array([np.eye(2)] * len(kpts))

        def waves(kpts, q):
            return np.array([np.eye(2)] * len(kpts))

        motion = fermi_surface_motion(matrices, waves, [[0.4, 0.0, 0.0]], 0.08 + 0.5 * split * np.array([[-1.0, 1.0]]), [turn], 0.08, T)
        assert np.allclose(motion.speed2[0], [0.01, 0.16], rtol=1e-4)
        assert np.allclose(np.abs(motion.mo_coeff[0]), [[0.0, 1.0], [1.0, 0.0]], atol=1e-2)
        found.append((motion.drude, motion.drude_levels))
    assert np.allclose(found[0], found[1], rtol=0.0, atol=1e-3 * found[0][1])   # D is a small difference of such terms


def test_small_gaps_at_the_fermi_level():
    """Free electrons in a weak potential, three per cell, whose bands repel by 0.01 to 0.02 Ha where they cross. The long-wave response at the
    first bosonic frequency from true pair densities at a small q on a dense mesh, against D on coarse ones."""
    b = 2.0 * np.pi / 5.4 * np.array([[1.0, 1.0 / np.sqrt(3.0), 0.0], [0.0, 2.0 / np.sqrt(3.0), 0.0], [0.0, 0.0, 0.1]])
    G = np.array([(i, j, 0) for i in range(-2, 3) for j in range(-2, 3)]) @ b
    apart = np.linalg.norm(G[:, None] - G, axis=2)
    potential = np.where(np.abs(apart - np.linalg.norm(b[0])) < 1e-6, 0.008, 0.0)

    def matrices(kpts):
        return np.array([np.diag(0.5 * ((k + G) ** 2).sum(axis=1)) + potential for k in kpts]), np.array([np.eye(len(G))] * len(kpts))

    def waves(kpts, q):
        return np.array([np.eye(len(G))] * len(kpts))

    def motion(n):
        kpts = mesh(b, n)
        e, C, mu = filled(matrices, kpts, 3.0)
        return fermi_surface_motion(matrices, waves, kpts, e, C, mu, T), e, C, mu, kpts

    dense, e, C, mu, kpts = motion(30)
    q, nu, response = np.array([1e-3, 0.0, 0.0]), 2.0 * np.pi * T, 0.0
    moved = np.linalg.eigh(matrices(kpts + q)[0])
    for e1, C1, e2, C2 in zip(e, C, *moved):
        f1, f2 = (1.0 - np.tanh((x - mu) / (2.0 * T)) for x in (e1, e2))
        D = e2 - e1[:, None]
        response += (np.abs(C1.conj().T @ C2) ** 2 * (f1[:, None] - f2) * D / (nu ** 2 + D ** 2)).sum() / len(kpts)
    exact = response * nu ** 2 / 1e-6
    print(f'long wave {exact:.3f}, 30x30 {dense.drude:.3f}, {dense.drude_levels:.3f} at the Fermi surface')
    assert dense.drude == pytest.approx(exact, rel=1e-2) and dense.drude_levels < 0.95 * exact
    for n in (4, 5, 6):
        coarse = motion(n)[0]
        print(f'{n}x{n}: {coarse.drude:.3f}, {coarse.drude_levels:.3f} at the Fermi surface')
        assert coarse.drude == pytest.approx(exact, rel=0.2 if n == 4 else 0.02)


def made_layer(basis, n):
    a = 6.2
    cell = gto.M(atom='Li 0 0 0', a=[[a, 0, 0], [0, a, 0], [0, 0, 32.0]], unit='B', basis=basis, pseudo='gth-pade',
                 dimension=2, spin=None, verbose=0, precision=1e-9)
    mf = scf.addons.smearing_(dft.KRKS(cell, cell.make_kpts([n, n, 1]), xc='lda,vwn').density_fit(), sigma=T, method='fermi')
    mf.conv_tol = 1e-10
    mf.kernel()
    assert mf.converged
    return mf


@pytest.fixture(scope='module')
def layer():
    return made_layer('gth-szv', 3)


def test_layer_moves_as_its_bands(layer):
    fit, made = layer.with_df._cderi, layer.with_df
    motion = motion_of_mean_field(layer)
    assert layer.with_df is made and made._cderi is fit and made.kpts_band is None
    kpts, step = np.asarray(layer.kpts), 2e-3
    moved = np.concatenate([kpts + step * np.array(d) for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))])
    bands = np.array([scipy.linalg.eigh(h, s, eigvals_only=True) for h, s in zip(*mean_field_matrices(layer)[0](moved))])
    xp, xm, yp, ym = bands.reshape((4, len(kpts), -1))
    v2 = ((xp - xm) ** 2 + (yp - ym) ** 2) / (2.0 * step) ** 2
    lowest = np.asarray(layer.mo_energy)[:, 1]            # level 0 is the 1s
    print(f'speeds of the valence band up to {np.sqrt(motion.speed2[:, 1].max()):.3f}; Drude weight {motion.drude:.3f}, '
          f'{motion.drude_levels:.3f} from the Fermi surface; width {np.ptp(lowest):.3f} Ha')
    assert motion.speed2[:, 1].max() > 0.05
    assert np.allclose(motion.speed2[:, 1], v2[:, 1], rtol=2e-3, atol=1e-6)
    assert 0.2 < motion.drude < 2.0


def test_pair_densities_of_the_layer_in_a_long_wave():
    """The dipoles of the basis on real orbitals: the overlap of k and k + q changes from both sides, X + X^+ = dS/dk, and
    <m k|e^{-iqr}|n k+q> = -q v_mn/(e_m - e_n) between different levels, both against integrals at a small q. What is left is of
    order q^2, on pairs that symmetry forbids to first order."""
    layer = made_layer('gth-dzvp', 2)                 # with p functions, whose dipoles with s are large
    matrices, waves = mean_field_matrices(layer)
    kpts, step = np.asarray(layer.kpts), 2.5e-4
    q = step * np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    X = [(waves(kpts, d) - waves(kpts, -d)) / (2.0 * step) for d in q]
    H, S = (np.asarray(x).reshape((2, 2, len(kpts)) + x.shape[1:]) for x in matrices(np.concatenate([kpts + s * d for d in q for s in (1, -1)])))
    dH, dS = ((x[:, 0] - x[:, 1]) / (2.0 * step) for x in (H, S))
    seen, worst = 0.0, 0.0
    for i, d in enumerate(q):
        assert np.abs(X[i] + X[i].conj().swapaxes(1, 2) - dS[i]).max() < 1e-5 * np.abs(dS[i]).max()
        assert np.abs(X[i] - 0.5 * dS[i]).max() > 1e-2 * np.abs(dS[i]).max()
        made = waves(kpts, d)
        for k, (e, C) in enumerate(zip(np.asarray(layer.mo_energy), layer.mo_coeff)):
            around = [np.concatenate([x[0, :1, k], *x[:, :, k]]) for x in (H, S)]     # the first, at k itself, is not read
            v = _velocities(e, C, *around, [x[k] for x in X], step)[i]
            pair = np.abs(C.conj().T @ made[k] @ scipy.linalg.eigh(H[i, 0, k], S[i, 0, k])[1])
            for m in range(len(e)):
                for n in range(len(e)):
                    if np.abs(np.delete(e, n) - e[n]).min() < 0.02 or m == n:
                        continue                      # one level at k + q for the one at k
                    want = step * abs(v[m, n] / (e[m] - e[n]))
                    seen, worst = max(seen, want), max(worst, abs(pair[m, n] - want))
    print(f'largest pair density {seen:.2e}, largest error {worst:.1e}')
    assert seen > 1e-3 and worst < 1e-2 * seen


def test_refusals(layer):
    levels = np.asarray(layer.mo_energy) + 1e-3
    with pytest.raises(ValueError, match='not converged'):
        fermi_surface_motion(*mean_field_matrices(layer), layer.kpts, levels, layer.mo_coeff, levels.mean(), T)
    with pytest.raises(NotImplementedError, match='without exact exchange'):
        mean_field_matrices(scf.KRHF(layer.cell, layer.kpts))
    with pytest.raises(ValueError, match='Fermi smearing'):
        motion_of_mean_field(dft.KRKS(layer.cell, layer.kpts))


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-v', '-s']))
